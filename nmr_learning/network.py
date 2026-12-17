"""Phase-sensitive projections and a dense, variable-count trajectory detector."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class Acquisition:
    """One row per spectrum, with fractions and masks indexed by increment."""

    fraction: Tensor
    shift: Tensor  # common displacement in direct pixels
    delay: Tensor  # indirect dwell units
    n_step: Tensor  # ppm per native indirect bin
    observed: Tensor

    @property
    def phase(self):
        n = self.fraction.shape[1]
        j = torch.arange(n, device=self.fraction.device)
        return (j + self.delay[:, None]) * (2 * torch.pi / n)

    @property
    def weights(self):
        n = self.fraction.shape[1]
        t = torch.arange(n, device=self.fraction.device) / n
        w = torch.exp(-t)
        w[0] *= 0.25
        return w * self.observed

    def pivots(self):
        """Reference H near the mean signal and N near the largest phase sensitivity."""
        w = self.weights
        v = w * self.phase.square()
        g = self.fraction
        return (w * g).sum(1) / w.sum(1), (v * g).sum(1) / v.sum(1)


def shift_traces(signal, offsets, margin):
    """Sample complex traces along trial proton motions without wrapping the edges."""
    b, n, width = signal.shape
    x = torch.arange(margin, width - margin, device=signal.device)
    sample = (offsets[..., None] + x).flatten(2)
    inside = (sample >= 0) & (sample <= width - 1)
    indices = sample.floor().long().clamp(0, width - 2)
    left = signal.gather(2, indices)
    right = signal.gather(2, indices + 1)
    return (left + (right - left) * (sample - indices)) * inside


def project(signal, scan, rows=None, margin=0):
    """Make the same features on simulated patches and complete experimental scans.

    Seven trial H displacements each give five complex projections. Two are
    signed moments that expose residual motion, two probe opposite N motions.
    The frequency grid is sampled at half a native bin.
    """
    b, n, _ = signal.shape
    device = signal.device
    rows = rows or 2 * n
    gh, gn = scan.pivots()
    phase = scan.phase
    h = scan.fraction - gh[:, None]
    u = phase * (scan.fraction - gn[:, None])
    trials = scan.shift[:, None] + torch.arange(-12, 13, 4, device=device)
    shifted = shift_traces(signal, h[:, :, None] * trials[:, None, :], margin)

    leverage = u.abs().amax(1)
    df = torch.minimum(0.55 / scan.n_step, 2.2 / leverage.clamp_min(0.01))
    chirp = torch.polar(torch.ones_like(u), u * df[:, None])
    weights = torch.stack((torch.ones_like(u), h, u, chirp, chirp.conj()), 1)
    weights = weights * scan.weights[:, None, :]
    weights = weights / weights.abs().sum(2, keepdim=True).clamp_min(1e-4)
    freq = (torch.arange(rows, device=device) - rows // 2) * 0.5
    basis = torch.exp(-1j * freq[:, None] * phase[:, None, :])
    transform = (basis[:, None] * weights[:, :, None]).flatten(1, 2)
    values = torch.bmm(transform, shifted).view(b, 5, rows, 7, -1)
    values = values.transpose(2, 3).flatten(1, 2)
    values = torch.asinh(torch.cat((values.real, values.imag), 1)) / 3

    meta = torch.stack(
        (
            gh,
            gn,
            scan.shift / 12,
            scan.n_step,
            leverage / 2,
            df,
            scan.delay,
            scan.observed.float().mean(1),
            h.abs().mean(1),
            u.abs().mean(1),
        ),
        dim=1,
    )
    planes = meta[:, :, None, None].expand(-1, -1, rows, values.shape[-1])
    return torch.cat((values, planes), 1)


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

    def __init__(self):
        super().__init__()
        width = 64
        self.layers = nn.Sequential(
            conv(80, width, 1),
            nn.SiLU(),
            *(Residual(width) for _ in range(5)),
            nn.Conv2d(width, 6, 1),
        )
        nn.init.constant_(self.layers[-1].bias[0], -3.5)

    def forward(self, x):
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
    np.savez_compressed(path, version=1, threshold=threshold, **weights)


def load_detector(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if int(data["version"]) != 1:
            raise ValueError("Unsupported trajectory detector version")
        model = Detector()
        params = {name: torch.from_numpy(data[name]) for name in model.state_dict()}
        model.load_state_dict(params)
        threshold = float(data["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid detection threshold in checkpoint")
    return model.eval(), threshold
