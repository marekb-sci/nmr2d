"""Generate mixed-domain time series around imperfect candidate trajectories."""

from dataclasses import dataclass

import torch

from .sequence import N_SCALE, RADIUS, X_SCALE, features
from .synthetic import Simulator, schedule


@dataclass
class Series:
    inputs: torch.Tensor
    targets: torch.Tensor
    observed: torch.Tensor
    profile: torch.Tensor
    envelope: torch.Tensor
    true_fraction: torch.Tensor
    path: torch.Tensor  # physical displacement before subtracting the candidate
    h_step: torch.Tensor | None = None


ENVELOPES = ("decay", "growth", "flat", "recovery", "transient", "mixed")


class SeriesSimulator(Simulator):
    """Simulate a central resonance in coordinates relative to a coarse fit."""

    def __init__(
        self,
        device,
        seed,
        *,
        trajectory="curved",
        amplitude="variable",
        simulation="calibrated",
        gap_probability=None,
        calibration=None,
    ):
        super().__init__(
            device,
            seed,
            trajectory=trajectory,
            amplitude=amplitude,
            simulation=simulation,
            gap_probability=gap_probability,
            calibration=calibration,
        )

    def profiles(self, b, t):
        rand = self.uniform
        profile = torch.bucketize(rand(b), t.new_tensor([0.38, 0.78, 0.92]))
        params = torch.stack(
            (
                0.05 + 0.29 * rand(b),
                1 + 1.4 * rand(b),
                0.06 * rand(b),
                0.06 + 0.21 * rand(b),
                0.44 + 0.2 * rand(b),
            ),
            dim=1,
        )
        g = schedule(t, profile, params)
        jitter = self.normal(b, 5) * t.new_tensor([0.006, 0.05, 0.004, 0.009, 0.006])
        estimated = schedule(t, profile, (params + jitter).clamp_min(0.001))
        return profile, g, estimated

    def heights(self, b, t):
        u = self.uniform
        envelope = (len(ENVELOPES) * u(b)).long()
        center = 0.12 + 0.76 * u(b, 1)
        width = 0.06 + 0.21 * u(b, 1)
        bump = torch.exp(-0.5 * ((t - center) / width) ** 2)
        rate = 0.2 + 2.8 * u(b, 1)
        amplitude = torch.exp(-rate * t)
        growth = torch.exp(0.65 * rate * (t - 1))
        flat = torch.ones_like(amplitude)
        recovery = 1 - (0.25 + 0.7 * u(b, 1)) * bump
        transient = 0.18 + u(b, 1) + bump
        mixed = amplitude * (1 + (2 * u(b, 1) - 0.8) * bump)
        curves = torch.stack(
            (amplitude, growth, flat, recovery, transient, mixed), dim=1
        )
        chosen = curves[torch.arange(b, device=t.device), envelope]
        noise = self.normal(b, 1, 7)
        modulation = torch.nn.functional.interpolate(
            noise, size=len(t), mode="linear", align_corners=True
        )
        chosen *= torch.exp(modulation[:, 0] * 0.065)
        if self.amplitude == "constant":
            return flat, torch.full_like(envelope, ENVELOPES.index("flat"))
        return chosen / chosen.mean(1, keepdim=True), envelope

    def motion(self, t, g, estimated, amp, profile):
        b = len(g)
        u = self.uniform
        # Both temperature and elapsed acquisition time matter. Time terms
        # need not reverse when the sample cools.
        harmonics = torch.arange(1, 4, device=t.device) * torch.pi
        waves = torch.cat(
            (
                torch.sin(g[:, :, None] * harmonics),
                torch.sin(t[:, None] * harmonics).expand(b, -1, -1),
            ),
            dim=-1,
        )
        coeff = (
            self.normal(b, 6, 2).clamp(-2, 2)
            * t.new_tensor([1, 0.45, 0.18, 0.65, 0.36, 0.15])[:, None]
        )
        shape = waves @ coeff
        size = (0.15 + 1.4 * u(b, 2)) * (profile != 3)[:, None]
        bend = shape * size[:, None, :] * t.new_tensor([1.5, 0.07])
        if self.trajectory == "linear":
            bend.zero_()
        travel = self.normal(b, 2) * t.new_tensor([4.0, 0.15]) + t.new_tensor(
            [-9.0, 0.0]
        )
        travel[profile == 3] = 0
        path = g[..., None] * travel[:, None, :] + bend
        # Even a straight physical path can have a nonlinear residual when
        # the initial estimate of the heating schedule is imperfect.
        bend += (g - estimated)[:, :, None] * travel[:, None, :]

        # Remove the part a straight endpoint estimate can absorb. Its
        # accuracy is better later in t1 for nitrogen and at high signal.
        weights = amp.square()[:, :, None] * torch.stack(
            (torch.ones_like(t), t.square()), dim=1
        )
        weights /= weights.sum(1, keepdim=True)
        middle = (weights * estimated[:, :, None]).sum(1, keepdim=True)
        centered = estimated[:, :, None] - middle
        slope = (weights * centered * bend).sum(1, keepdim=True) / (
            weights * centered.square()
        ).sum(1, keepdim=True).clamp_min(1e-6)
        center = (weights * bend).sum(1, keepdim=True)
        residual = bend - center - centered * slope
        # Allow seed error even on perfectly straight tracks.
        error = 0.3 + 1.4 * u(b, 1, 1)
        shift = self.normal(b, 1, 2) * t.new_tensor([0.35, 0.018])
        tilt = self.normal(b, 1, 2) * t.new_tensor([1.1, 0.08])
        x, dn = (residual + error * (shift + tilt * centered)).unbind(2)
        return x, dn, path

    def sample(self, size, n):
        if self.simulation == "calibrated":
            from .windows import temporal_batch

            return temporal_batch(self, size, n)
        return self._legacy(size, n)

    def _legacy(self, size, n):
        b = size
        t = torch.linspace(0, 1, n, device=self.device)
        u, normal = self.uniform, self.normal
        profile, g, estimated = self.profiles(b, t)
        amp, envelope = self.heights(b, t)
        x, dn, path = self.motion(t, g, estimated, amp, profile)
        delay = 0.5 * (u(b, 1) < 0.5)
        phase = (
            2
            * torch.pi
            * (torch.arange(n, device=t.device) + delay)
            / (32 + 6 * u(b, 1))
        )
        strength = torch.exp(0.8 + 4.0 * u(b, 1))
        height = strength * amp
        scale = strength[:, 0] * torch.exp(0.2 * normal(b))
        phase0 = (0.025 + 0.19 * u(b, 1) ** 4) * normal(b, 1)
        # Interpolate onto the subpixel direct grid exactly as at inference.
        frac = (u(b, 1) + (13 * normal(b, 1)) * estimated).remainder(1)
        columns = torch.arange(-RADIUS, RADIUS + 2, device=t.device) - frac[:, :, None]

        def render(center, nitrogen, rotation, amplitude):
            width = (1.3 + u(b, 1) + 0.24 * g * normal(b, 1)).clamp(0.9, 3.8)
            skew = 0.045 * normal(b, 1, 1)
            mix = (0.5 + 0.2 * normal(b, 1, 1)).clamp(0.05, 0.95)
            z = (columns - center[:, :, None]) / width[:, :, None]
            line = (1 - mix + skew * z) / (1 + z.square()) + mix * torch.exp(
                -0.693147 * z.square()
            )
            return (
                torch.polar(amplitude, phase * nitrogen + rotation)[:, :, None] * line
            )

        signal = render(x, dn, phase0, height)
        for _ in range(3):
            offset = 19 * (u(b, 1) - 0.5) + 4 * (g - 0.5) * normal(b, 1)
            frequency = (0.5 + 28 * u(b, 1).square()) * (
                u(b, 1) - 0.5
            ) + 0.25 * g * normal(b, 1)
            amount = (u(b, 1) < 0.6) * strength * torch.exp(1.05 * normal(b, 1) - 0.7)
            decay = torch.exp(-2 * t * u(b, 1))
            if self.amplitude == "constant":
                decay = torch.ones_like(decay)
            signal += render(
                offset,
                frequency,
                0.07 * normal(b, 1),
                amount * decay,
            )
        signal += torch.complex(normal(*signal.shape), normal(*signal.shape))
        lines = signal[:, :, :-1] + frac[:, :, None] * (
            signal[:, :, 1:] - signal[:, :, :-1]
        )
        # Include both scattered omissions and contiguous blocks.
        observed = u(b, n) > 0.23 * (u(b, 1) < 0.32)
        observed &= abs(t - u(b, 1)) > (0.02 + 0.055 * u(b, 1)) * (u(b, 1) < 0.22)
        inputs = features(lines, estimated, phase, scale, observed)
        targets = torch.stack(
            (x / X_SCALE, dn / N_SCALE, (height / scale[:, None]).log()), dim=1
        )
        return Series(inputs, targets, observed, profile, envelope, g, path)
