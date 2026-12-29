"""Synthetic detector crops, with the original generator retained for comparison."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .acquisition import PROFILES as PROFILES
from .calibration import default_calibration
from .features import Acquisition

ROWS = 32
WIDTH = 48
MARGIN = 24


@dataclass
class Batch:
    signal: Tensor
    scan: Acquisition
    labels: Tensor
    profile: Tensor
    true_fraction: Tensor
    path: Tensor  # direct pixel, native indirect bin
    envelope: Tensor  # relative height before receiver noise


def schedule(t, profile, params):
    """Delayed heating, optional cooling, or linear sampling in temperature."""
    tau, power, delay, cool, turn = params.unbind(-1)

    def rise(start, time_constant):
        age = (t - start[:, None]).clamp_min(0) / time_constant[:, None]
        return -torch.expm1(-age.pow(power[:, None]))

    g = rise(delay, tau)
    g = torch.where(profile[:, None] == 2, g * (1 - rise(turn, cool)), g)
    g = g / g.amax(1, keepdim=True).clamp_min(1e-6)
    return torch.where(((profile == 0) | (profile == 3))[:, None], t, g)


def trajectories(labels, fraction, bend):
    """Keep the physical endpoints fixed when changing path geometry."""
    g = fraction[:, None, :, None]
    start = labels[:, :, None, :2]
    delta = labels[:, :, None, 2:4] - start
    return start + g * delta + 4 * g * (1 - g) * bend[:, :, None, :]


def render(columns, phase, fraction, path, widths, shape, skew, offsets, amplitude):
    """Each increment has its own H line and N frequency at the same temperature."""
    x, f = path.unbind(-1)
    w0, w1 = widths.unbind(-1)
    w = w0[..., None] + fraction[:, None, :] * (w1 - w0)[..., None]
    z = (columns - x[..., None]) / w[..., None]
    square = z.square()
    mix = shape[..., None, None]
    line = (1 - mix + skew[..., None, None] * z) / (1 + square)
    line = line + mix * torch.exp(-0.69314718 * square)
    angle = phase[:, None, :] * f + offsets[..., None]
    oscillation = torch.polar(amplitude, angle)
    return (oscillation[..., None] * line).sum(1)


class Simulator:
    """A private random stream keeps train, validation and test samples separate."""

    def __init__(
        self,
        device,
        seed,
        *,
        trajectory="linear",
        amplitude="variable",
        simulation="calibrated",
        gap_probability=None,
        calibration=None,
    ):
        if trajectory not in ("linear", "curved"):
            raise ValueError(f"Unknown trajectory model {trajectory}")
        if simulation not in ("calibrated", "legacy"):
            raise ValueError(f"Unknown simulation {simulation}")
        if amplitude not in ("constant", "variable") and not (
            amplitude == "intrinsic" and simulation == "calibrated"
        ):
            raise ValueError(f"Unknown amplitude model {amplitude}")
        if simulation == "legacy" and calibration is not None:
            raise ValueError("Legacy simulations do not accept a calibration")
        self.calibration = None
        if simulation == "calibrated":
            self.calibration = calibration or default_calibration()
            if gap_probability is None:
                gap_probability = self.calibration.training.gap_probability
        if gap_probability is not None and not 0 <= gap_probability <= 1:
            raise ValueError("Gap probability must be between zero and one")
        self.simulation = simulation
        self.gap_probability = gap_probability
        self.rng = np.random.default_rng(seed)
        self.trajectory = trajectory
        self.amplitude = amplitude
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def uniform(self, *size):
        return torch.rand(size, device=self.device, generator=self.generator)

    def normal(self, *size):
        return torch.randn(size, device=self.device, generator=self.generator)

    def sample(self, size, n):
        if self.simulation == "calibrated":
            from .stream import detector_batch

            return detector_batch(self, size, n)
        return self._legacy(size, n)

    def _legacy(self, size, n):
        b, k = size, 10
        rand, normal = self.uniform, self.normal
        t = torch.linspace(0, 1, n, device=self.device)
        profile = torch.bucketize(rand(b), t.new_tensor([0.38, 0.81, 0.94]))
        params = torch.stack(
            (
                0.045 + 0.31 * rand(b).square(),
                0.85 + 1.65 * rand(b),
                0.065 * rand(b),
                0.05 + 0.25 * rand(b),
                0.43 + 0.2 * rand(b),
            ),
            dim=1,
        )
        g = schedule(t, profile, params)
        # Simulate imperfectly estimated heating curves. Labels always refer
        # to the physical cold and hot endpoints, even for a cooling leg.
        jitter = normal(b, 5) * t.new_tensor([0.006, 0.06, 0.004, 0.008, 0.006])
        estimated = schedule(t, profile, (params + jitter).clamp_min(0.001))
        observed = rand(b, n) >= (rand(b, 1) < 0.25) * 0.2
        n_step = (32 + 6 * rand(b)) / n
        delay = (rand(b) < 0.5).float() / 2
        stable = profile == 3
        typical = -(2 + 15 * rand(b)) * torch.where(rand(b) < 0.1, -1, 1)
        typical = typical.float().masked_fill(stable, 0)
        scan = Acquisition(
            estimated, typical + 0.65 * normal(b), delay, n_step, observed
        )

        # Sample positions around a well-observed part of each trajectory.
        # Two additional off-band peaks generate realistic Fourier side lobes.
        gh, gn = scan.pivots()
        spread = typical.abs()[:, None]
        dx = typical[:, None] + (1.45 + 0.35 * spread) * normal(b, k)
        df = (0.045 + 0.014 * spread) * normal(b, k) / n_step[:, None]
        dx = dx.clamp(-32, 24).masked_fill(stable[:, None], 0)
        df = df.clamp(-3.2, 3.2).masked_fill(stable[:, None], 0)
        x = rand(b, k) * (WIDTH + 4) - 2
        y = rand(b, k) * (ROWS + 2) - 1
        close = rand(b) < 0.45
        x[:, 1] = torch.where(close, x[:, 0] + normal(b) * 3, x[:, 1])
        y[:, 1] = torch.where(close, y[:, 0] + normal(b) * 2.4, y[:, 1])
        y[:, -2] = -1 - rand(b) * (n - ROWS / 2 - 2)
        y[:, -1] = ROWS + rand(b) * (n - ROWS / 2 - 2)
        x0 = x - dx * gh[:, None]
        f0 = (y - ROWS // 2) / 2 - df * gn[:, None]

        # Vary dynamic range between scans and within a scan. Empty patches
        # and weak peaks are important for learning a detection threshold.
        strength = torch.exp(1.0 + 3.6 * rand(b, 1) + 0.85 * normal(b, k))
        count = (1 + 8 * rand(b, 1)).floor()
        slots = torch.arange(k, device=self.device)
        present = ((slots < count) | (slots >= k - 2)) & (rand(b, 1) > 0.055)
        height = strength.clamp(1.1, 220) * present
        labels = torch.stack((x0, f0, x0 + dx, f0 + df, height), -1)

        width = 1.25 + 1.05 * rand(b, 1) + 0.22 * normal(b, k)
        widths = torch.stack((width, width + 0.27 * normal(b, k)), 2).clamp(0.95, 3.4)
        shape = (0.48 + 0.19 * normal(b, k)).clamp(0.04, 0.94)
        skew = 0.055 * normal(b, k)
        offsets = 0.03 * normal(b, 1) + 0.04 * normal(b, k)
        decay = 0.35 + 2.25 * rand(b, k, 1)
        envelope = torch.exp(-decay * t + 0.2 * normal(b, k, 1) * g[:, None, :])
        envelope *= (1 + 0.035 * normal(b, k, n)).clamp_min(0)
        envelope[..., 0] *= 0.55 + 0.6 * rand(b, k)
        envelope /= envelope.mean(2, keepdim=True)
        if self.amplitude == "constant":
            envelope = torch.ones_like(envelope)

        # A quadratic deformation in the motion coordinate leaves the labels
        # at cold and hot unchanged. Controls have no positional motion.
        bend = normal(b, k, 2).clamp(-2, 2)
        bend[..., 0] *= 1.5
        bend[..., 1] *= 0.065 / n_step[:, None]
        bend[stable] = 0
        if self.trajectory == "linear":
            bend.zero_()
        path = trajectories(labels, g, bend)
        columns = torch.arange(-MARGIN, WIDTH + MARGIN, device=self.device)
        signal = render(
            columns,
            scan.phase,
            g,
            path,
            widths,
            shape,
            skew,
            offsets,
            height[..., None] * envelope,
        )
        noise = torch.complex(normal(*signal.shape), normal(*signal.shape))
        signal = (signal + noise) * observed[..., None]

        valid = (
            (x.round() >= 0)
            & (x.round() < WIDTH)
            & (y.round() >= 0)
            & (y.round() < ROWS)
        )
        labels[..., 4] *= valid
        return Batch(signal, scan, labels, profile, g, path, envelope)
