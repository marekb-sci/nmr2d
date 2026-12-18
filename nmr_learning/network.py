"""Dense, variable-count detector for peak centers and displacements."""

import torch
from torch import nn
from torch.nn import functional as F

from .features import channel_mask


def conv(inputs, width, kernel):
    return nn.Sequential(
        nn.Conv2d(inputs, width, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(width),
    )


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            conv(width, width, 3), nn.SiLU(), conv(width, width, 3)
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Detector(nn.Module):
    """Predict a center logit, subpixel H/N offsets, H/N motion and log amplitude."""

    def __init__(self, width=64, feature_set="full"):
        super().__init__()
        if width < 1:
            raise ValueError("Detector width must be positive")
        self.width = width
        self.feature_set = feature_set
        self.register_buffer("input_mask", channel_mask(feature_set), persistent=False)
        self.layers = nn.Sequential(
            conv(80, width, 1),
            nn.SiLU(),
            *(Residual(width) for _ in range(5)),
            nn.Conv2d(width, 6, 1),
        )
        nn.init.constant_(self.layers[-1].bias[0], -3.5)

    def forward(self, x):
        if self.input_mask is not None:
            x = x * self.input_mask
        return self.layers(x).float()


def targets(labels, scan, rows, width):
    """Assign regression targets near the closest true center, ignoring empty slots.

    Labels contain x_start, f_start, x_hot, f_hot, mean height. A zero height
    denotes a missing peak. The inferred schedule is also used for decoding.
    """
    x0, f0, x1, f1, height = labels.unbind(-1)
    dx, df = x1 - x0, f1 - f0
    gh, gn = scan.pivots()
    x = x0 + gh[:, None] * dx
    y = (f0 + gn[:, None] * df) * 2 + rows // 2
    col = torch.arange(width, device=x.device)
    row = torch.arange(rows, device=x.device)
    r2 = (x[..., None, None] - col).square() + (
        y[..., None, None] - row[:, None]
    ).square()
    valid = (height > 0) & (x.round() >= 0) & (x.round() < width)
    valid = valid & (y.round() >= 0) & (y.round() < rows)
    distance, index = r2.masked_fill(~valid[..., None, None], 10000).min(1)

    def nearest(v):
        return v.gather(1, index.flatten(1)).view_as(distance)

    ox = nearest(x) - col
    oy = nearest(y) - row[:, None]
    center = (nearest(x.round()) == col) & (nearest(y.round()) == row[:, None])
    center = center & (distance < 1)
    fields = torch.stack(
        (
            ox,
            oy,
            nearest(dx - scan.shift[:, None]) / 5,
            nearest(df) / 0.6,
            nearest(height.clamp_min(0.1)).log() / 2,
        ),
        dim=1,
    )
    return center, distance, fields


def objective(prediction, truth):
    """Focal center loss and weighted, robust subpixel and motion regression."""
    center, distance, fields = truth
    logits = prediction[:, 0]
    p = logits.sigmoid()
    positive = F.softplus(-logits) * (1 - p).square()
    negative = F.softplus(logits) * p.square() * (1 - torch.exp(-distance / 2)).pow(4)
    detection = torch.where(center, positive, negative).sum() / center.sum().clamp_min(
        1
    )
    weight = torch.exp(-distance / 0.95) * (distance < 3)
    loss = F.smooth_l1_loss(prediction[:, 1:], fields, reduction="none", beta=0.1)
    regression = (loss * weight[:, None]).sum((0, 2, 3)) / weight.sum().clamp_min(1)
    x, y, dx, df, height = regression
    return detection + 0.8 * x + 1.6 * y + 1.3 * dx + df + 0.45 * height


def decode(prediction, scan, threshold):
    """Return one variable-length tensor of endpoints, amplitude and score per scan."""
    logits = prediction[:, 0]
    scores = logits.sigmoid()
    maxima = F.max_pool2d(logits, 3, 1, 1)
    batch, row, col = torch.where((logits == maxima) & (scores >= threshold))
    _, ox, oy, dh, dn, amplitude = prediction[batch, :, row, col].unbind(1)
    gh, gn = scan.pivots()
    dx = dh * 5 + scan.shift[batch]
    df = dn * 0.6
    x0 = col + ox - gh[batch] * dx
    f0 = (row + oy - logits.shape[1] // 2) / 2 - gn[batch] * df
    height = torch.exp((2 * amplitude).clamp(-3, 7))
    peaks = torch.stack((x0, f0, x0 + dx, f0 + df, height, scores[batch, row, col]), 1)
    counts = torch.bincount(batch, minlength=len(prediction)).tolist()
    return peaks.split(counts)


def save_detector(path, model, threshold):
    """Export tensor arrays only, including batch statistics and operating point."""
    import numpy as np

    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(
        path,
        version=2,
        threshold=threshold,
        width=model.width,
        feature_set=model.feature_set,
        **weights,
    )


def load_detector(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        version = int(data["version"])
        if version not in (1, 2):
            raise ValueError("Unsupported trajectory detector version")
        width = int(data["width"]) if version == 2 else 64
        feature_set = str(data["feature_set"]) if version == 2 else "full"
        if data["layers.0.0.weight"].shape[0] != width:
            raise ValueError("Inconsistent detector width")
        model = Detector(width, feature_set)
        params = {name: torch.from_numpy(data[name]) for name in model.state_dict()}
        model.load_state_dict(params)
        threshold = float(data["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid detection threshold in checkpoint")
    return model.eval(), threshold
