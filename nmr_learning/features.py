"""Phase-sensitive projections of the mixed-domain HSQC signal."""

from dataclasses import dataclass

import torch
from torch import Tensor

from . import FEATURE_SETS


@dataclass
class Acquisition:
    """One row per spectrum, with fractions and masks indexed by increment."""

    fraction: Tensor
    shift: Tensor  # common displacement in direct pixels
    delay: Tensor  # indirect dwell units
    n_step: Tensor  # ppm per native indirect bin
    observed: Tensor
    h_step: Tensor | None = None  # ppm per direct pixel for validation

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


def channel_mask(feature_set):
    """Hold input dimensionality fixed when removing a family of projections."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown detector feature set {feature_set}")
    if feature_set == "full":
        return None
    mask = torch.ones(80)
    # First 70 channels are real/imaginary × 5 projections × 7 trial shifts.
    signal = mask[:70].view(2, 5, 7)
    if feature_set == "no-moments":
        signal[:, 1:3] = 0
    elif feature_set == "no-chirps":
        signal[:, 3:5] = 0
    elif feature_set == "no-metadata":
        mask[70:] = 0
    return mask.view(1, 80, 1, 1)
