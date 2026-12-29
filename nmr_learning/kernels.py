"""Fast localized sampling of the same windowed FIDs used for full spectra."""

from functools import lru_cache

import numpy as np
import torch
from scipy.fft import ifft
from torch.nn.functional import grid_sample

from .acquisition import COLUMNS, MAX_RATE_H
from .processing import oscillation, window

RADIUS = 48
MARGIN = RADIUS + 3  # room for subpixel displacements and both doublet components


@lru_cache(maxsize=6)
def _bank(points, sw, device):
    """Complex singlet kernels, indexed by integer decay rate and 1/32 pixel."""
    resolution = 32
    t = np.arange(points) / sw
    rate = np.arange(MAX_RATE_H + 1)[:, None]
    fid = np.exp(-rate * t) * window(points)
    # Keep only the central part of the zero-filled transform. Processing
    # in blocks keeps host memory small during the first batch on Colab.
    indices = np.arange(-MARGIN * resolution, MARGIN * resolution + 1)
    bank = np.empty((len(fid), len(indices)), dtype=np.complex64)
    for i in range(0, len(fid), 8):
        response = ifft(fid[i : i + 8], n=resolution * COLUMNS, norm="forward")
        bank[i : i + 8] = response[:, indices]
    xy = np.stack((bank.real, bank.imag))
    return torch.as_tensor(xy, device=device)[None]


def lines(pop, device):
    """Return column indices and complex contributions for every peak and row."""
    p = pop.protocol
    bank = _bank(p.direct_points, p.h_sw, device)
    x = torch.as_tensor(pop.x, device=device, dtype=torch.float32)
    rate = torch.as_tensor(pop.rate_h, device=device, dtype=torch.float32)
    dispersion = torch.as_tensor(pop.dispersion, device=device, dtype=torch.float32)
    half_j = torch.as_tensor(
        pop.coupling * COLUMNS / (2 * p.h_sw), device=device, dtype=torch.float32
    )[:, None, None]
    columns = x.round().long()[..., None] + torch.arange(
        -RADIUS, RADIUS + 1, device=device
    )
    distance = columns - x[..., None]
    # Include the exact center for normalization, even between sample points.
    distance = torch.cat((torch.zeros_like(distance[..., :1]), distance), dim=-1)

    def singlet(d):
        grid = torch.stack(
            (d / MARGIN, (2 * rate[..., None] / MAX_RATE_H - 1).expand_as(d)), -1
        )
        grid = grid.flatten(0, 1)[None]
        result = grid_sample(bank, grid, align_corners=True)
        return result[0].reshape(2, *d.shape)

    absorption, quadrature = singlet(distance - half_j) + singlet(distance + half_j)
    profile = absorption[..., 1:] + dispersion[:, None, None] * quadrature[..., 1:]
    extra = p.first_point - 0.5
    norm = absorption[..., :1] + 2 * extra
    profile = profile / norm
    weights = torch.as_tensor(oscillation(pop), device=device, dtype=torch.complex64)
    center = columns[..., RADIUS]
    coefficient = weights * 2 / norm[..., 0]
    wings = _wings(center, coefficient, rate / p.h_sw, dispersion)
    if extra:
        # The k=0 term is constant over the entire direct plane.
        wings += extra * coefficient.sum(0)[:, None]
    return columns, profile * weights[..., None], wings


@lru_cache(maxsize=2)
def _wing_kernels(device):
    """Far from the center, the first two terms of the geometric FID sum."""
    d = torch.arange(COLUMNS, device=device) - COLUMNS // 2
    angle = d * (torch.pi / COLUMNS)
    use = d.abs() > RADIUS
    absorption = torch.where(use, 0.25 / angle.sin().square(), 0)
    dispersion = torch.where(use, 0.5 / angle.tan(), 0)
    return torch.fft.fft(
        torch.fft.ifftshift(torch.stack((absorption, dispersion)), dim=1)
    )


def _wings(center, weight, decay, dispersion):
    # The long 1/x dispersive tails of strong peaks would otherwise vanish
    # abruptly at the edge of a local kernel. Convolve their two coefficients
    # at the nearest grid point, keeping the near field entirely subpixel.
    coefficients = torch.stack((weight * decay, weight * dispersion[:, None]))
    plane = weight.new_zeros((2, center.shape[1], COLUMNS))
    plane.scatter_add_(
        2, center.T[None].expand(2, -1, -1), coefficients.transpose(1, 2)
    )
    basis = _wing_kernels(weight.device)
    return torch.fft.ifft((torch.fft.fft(plane) * basis[:, None]).sum(0))


def combine(columns, values, wings):
    """Sum sparse local lines into a common acquisition without edge wrapping."""
    rows = columns.shape[1]
    result = wings.clone()
    result.scatter_add_(
        1,
        columns.transpose(0, 1).reshape(rows, -1),
        values.transpose(0, 1).reshape(rows, -1),
    )
    return result
