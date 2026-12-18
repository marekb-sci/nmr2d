"""Estimate per-increment motion and height around a detected HSQC peak."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RADIUS = 8
CHANNELS = 2 * RADIUS + 1
X_SCALE = 1.5  # direct pixels
N_SCALE = 0.08  # ppm


def features(lines, fraction, phase, scale, observed):
    """Align the receiver scale and expose the delay and missing samples.

    lines holds one complex direct-axis window per pair after demodulation
    at the estimated nitrogen frequency. phase is in radians per ppm.
    """
    t = torch.linspace(0, 1, lines.shape[1], device=lines.device)
    signal = lines * observed[:, :, None] / scale[:, None, None]
    xy = torch.asinh(torch.cat((signal.real, signal.imag), dim=2))
    metadata = torch.stack(
        (
            fraction,
            phase / 20,
            observed.float(),
            t.expand_as(phase),
            (scale.log() / 4)[:, None].expand_as(phase),
        ),
        dim=2,
    )
    return torch.cat((xy, metadata), dim=2).transpose(1, 2).contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(
                width, width, 5, padding=2 * dilation, dilation=dilation, bias=False
            ),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class TrajectoryNet(nn.Module):
    """Predict an H offset, N offset and log height at every complex increment."""

    def __init__(self, width=64):
        super().__init__()
        if width < 1:
            raise ValueError("Temporal width must be positive")
        self.width = width
        self.layers = nn.Sequential(
            nn.Conv1d(2 * CHANNELS + 5, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            *(TemporalBlock(width, d) for d in (1, 2, 4, 8, 16, 8, 4, 2, 1)),
            nn.Conv1d(width, 3, 1),
        )

    def forward(self, x):
        return self.layers(x).float()


def objective(prediction, truth):
    """Supervise both positions, the height and their changes between samples."""
    residual = prediction - truth
    velocity = residual.diff(dim=-1)
    loss = F.smooth_l1_loss(
        residual, torch.zeros_like(residual), beta=0.10, reduction="none"
    )
    slope = F.smooth_l1_loss(
        velocity, torch.zeros_like(velocity), beta=0.025, reduction="none"
    )
    average = loss.mean((0, 2)) + 0.55 * slope.mean((0, 2))
    return average[0] + 0.6 * average[1] + average[2]


def save(path, model):
    arrays = {name: v.detach().cpu().numpy() for name, v in model.state_dict().items()}
    np.savez_compressed(path, trajectory_version=2, width=model.width, **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        version = int(data["trajectory_version"])
        if version not in (1, 2):
            raise ValueError("Unknown trajectory network version")
        width = int(data["width"]) if version == 2 else 64
        if data["layers.0.weight"].shape[0] != width:
            raise ValueError("Inconsistent temporal width")
        model = TrajectoryNet(width)
        model.load_state_dict(
            {k: torch.from_numpy(data[k]) for k in model.state_dict()}
        )
    return model.eval()
