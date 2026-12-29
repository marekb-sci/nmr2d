"""Use whole synthetic acquisitions for detector and temporal training."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from . import kernels
from .acquisition import COLUMNS, PROFILES, Population, draw, protocol
from .calibration import default_calibration
from .features import Acquisition
from .processing import background, distort, instrument, noise_scale


def random_protocol(rng, n, calibration=None):
    """Sample from the configured protocol mixture without replaying measured data."""
    calibration = calibration or default_calibration()
    t = calibration.training
    if n == 64:
        proteins, weights = ("GB3", "PDZ", "GB1"), t.weights_64
    elif n == 128:
        proteins, weights = ("GB3", "PDZ"), t.weights_128
    else:
        raise ValueError("Use 64 or 128 quadrature pairs")
    # NumPy's uniform choice consumes a different draw from weighted choice.
    prob = None if min(weights) == max(weights) else np.array(weights) / sum(weights)
    protein = rng.choice(proteins, p=prob)

    def choose(profile, start, hot=None, slow=False):
        return protocol(
            protein,
            profile,
            n,
            start_c=start,
            hot_c=hot,
            slow=slow,
            calibration=calibration,
        )

    if rng.random() < t.control_probability:
        starts = getattr(t, protein.lower() + "_controls_c")
        return choose("control", float(rng.choice(starts)))
    if protein == "GB1":
        start = float(rng.choice(t.gb1_starts_c))
        return choose("exponential", start, start + t.gb1_span_k)
    ramp = (
        t.pdz_64_ramp_probability
        if protein == "PDZ" and n == 64
        else t.ramp_probability
    )
    if rng.random() < ramp:
        profile = "cycle" if rng.random() < t.cycle_probability else "linear"
        slow = (
            protein == "GB3"
            and n == 128
            and profile == "linear"
            and rng.random() < t.slow_probability
        )
        return choose(profile, *t.ramp_c, slow=slow)
    steps = t.gb3_steps_c if protein == "GB3" else t.pdz_steps_c
    if n == 128:
        steps += t.extra_steps_128_c
    return choose("exponential", *steps[rng.integers(len(steps))])


def _estimate(pop, rng):
    """Approximate errors of the envelope-based schedule and shift estimates."""
    p = pop.protocol
    t = p.calibration.training
    g = pop.fraction
    if p.profile == "control":
        # Stable controls are still offered to the detector as possible ramps.
        return np.linspace(0, 1, p.pairs), rng.normal(0, t.shift_sd_pixels)
    if p.profile != "linear":
        warp = rng.normal(0, t.warp_sd[0]) + rng.normal(0, t.warp_sd[1]) * (2 * g - 1)
        g = np.clip(g + g * (1 - g) * warp, 0, 1)
    shift = np.median(pop.x[:, g.argmax()] - pop.x[:, 0])
    return g, shift + rng.normal(
        0, t.shift_sd_pixels + t.shift_relative_sd * abs(shift)
    )


@dataclass
class Scene:
    pop: Population
    estimated: np.ndarray
    shift: float
    observed: np.ndarray
    noise: torch.Tensor
    columns: torch.Tensor
    values: torch.Tensor
    wings: torch.Tensor

    @property
    def device(self):
        return self.noise.device

    def tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def metadata(self, count):
        p = self.pop.protocol
        return (
            self.tensor(self.estimated).expand(count, -1),
            self.tensor(self.observed, torch.bool).expand(count, -1),
            self.tensor(PROFILES.index(p.profile), torch.long).expand(count),
            self.tensor(self.pop.fraction).expand(count, -1),
            self.tensor(p.h_step).expand(count),
        )


def scene(p, rng, device, trajectory, amplitude, gap_probability):
    pop = draw(p, rng, trajectory=trajectory, amplitude=amplitude)
    ratio, phase = instrument(p, rng)
    # Inference corrects the global phase and gain before either network.
    # Here that correction is known. Local per-peak phase errors remain.
    noise = background(p, rng)
    scale = noise_scale(noise, p)
    pop = replace(pop, height=pop.height / scale)
    noise = distort(noise / scale, 1 / ratio, -phase)
    noise = torch.as_tensor(noise, dtype=torch.complex64, device=device)
    estimated, shift = _estimate(pop, rng)
    observed = np.ones(p.pairs, dtype=bool)
    if rng.random() < gap_probability:
        gaps = p.calibration.gaps
        scattered = int(p.pairs * gaps.scatter_fraction)
        length = int(p.pairs * gaps.block_fraction)
        observed[rng.choice(p.pairs, scattered, replace=False)] = False
        start = rng.integers(1, p.pairs - length)
        observed[start : start + length] = False
    columns, values, wings = kernels.lines(pop, device)
    if p.baseline_points:
        # Only the long tails extend into the CBF region.
        wings -= wings[:, -p.baseline_points :].mean(1, keepdim=True)
    return Scene(pop, estimated, shift, observed, noise, columns, values, wings)


def scenes(stream, size, n, per_scan):
    """Each scan supplies several crops, without replay across minibatches."""
    if n not in (64, 128) or size < 1:
        raise ValueError("Use a positive batch size and 64 or 128 pairs")
    for start in range(0, size, per_scan):
        p = random_protocol(stream.rng, n, stream.calibration)
        sample = scene(
            p,
            stream.rng,
            stream.device,
            stream.trajectory,
            stream.amplitude,
            stream.gap_probability,
        )
        yield sample, min(per_scan, size - start)


def _crop(sample, count, rng):
    """Demodulate a complete FT1 patch at a randomly translated N center."""
    from .synthetic import MARGIN, ROWS, WIDTH

    pop = sample.pop
    p = pop.protocol
    x, f = pop.x, pop.f
    g = sample.estimated
    t = np.arange(p.pairs)
    phase = (t + p.delay) * (2 * np.pi / p.pairs)
    w = np.exp(-t / p.pairs) * sample.observed
    w[0] *= 0.25
    gh = np.average(g, weights=w)
    gn = np.average(g, weights=w * phase**2)
    hot = pop.fraction.argmax()
    xp = x[:, 0] + gh * (x[:, hot] - x[:, 0])
    fp = f[:, 0] + gn * (f[:, hot] - f[:, 0])

    # Keep both peak-centered crops and naturally empty parts of a scan.
    anchor = rng.choice(len(x), count, replace=False)
    policy = p.calibration.training
    focus = rng.random(count) < policy.focus_probability
    left = np.where(
        focus,
        xp[anchor] - rng.uniform(0, WIDTH, count),
        (p.h_left - rng.uniform(*policy.h_crop_ppm, count)) / p.h_step,
    )
    left = np.rint(left).astype(int).clip(MARGIN, COLUMNS - WIDTH - MARGIN)
    center = np.where(
        focus,
        fp[anchor] + rng.uniform(-policy.n_crop_bins, policy.n_crop_bins, count),
        rng.uniform(-p.pairs / 2, p.pairs / 2, count),
    )
    center = np.round(2 * center).clip(-p.pairs + ROWS // 2, p.pairs - ROWS // 2) / 2
    columns = left[:, None] + np.arange(-MARGIN, WIDTH + MARGIN)
    signal = sample.noise + kernels.combine(sample.columns, sample.values, sample.wings)
    signal = signal[:, sample.tensor(columns, torch.long)].transpose(0, 1)
    angle = sample.tensor(-center[:, None] * phase)
    signal = signal * torch.polar(torch.ones_like(angle), angle)[..., None]

    col = np.round(xp - left[:, None])
    row = np.round((fp - center[:, None]) * 2 + ROWS // 2)
    valid = (col >= 0) & (col < WIDTH) & (row >= 0) & (row < ROWS)
    # Pack just the in-band truth. Out-of-band lines still contribute to FT1.
    k = max(1, valid.sum(1).max())
    slots = np.argsort(~valid, axis=1, kind="stable")[:, :k]
    keep = np.take_along_axis(valid, slots, 1)
    path = np.stack(
        (x[slots] - left[:, None, None], f[slots] - center[:, None, None]), -1
    )
    height = pop.height[slots]
    mean = height.mean(2)
    labels = np.concatenate(
        (path[:, :, 0], path[:, :, hot], (mean * keep)[..., None]), axis=-1
    )
    return signal, labels, path, height / mean[..., None]


def detector_batch(stream, size, n):
    from .synthetic import Batch

    signals, crops, metadata = [], [], []
    for sample, count in scenes(
        stream, size, n, stream.calibration.training.crops_per_scan
    ):
        signal, *truth = _crop(sample, count, stream.rng)
        signals.append(signal)
        crops.append(truth)
        p = sample.pop.protocol
        meta = sample.metadata(count)
        info = sample.tensor([sample.shift, p.delay, p.n_step]).expand(count, -1)
        metadata.append((*meta, info))
    estimated, observed, profile, g, h_step, info = [
        torch.cat(a) for a in zip(*metadata)
    ]
    scan = Acquisition(estimated, *info.unbind(-1), observed, h_step)
    k = max(c[0].shape[1] for c in crops)

    def pack(arrays):
        out = np.zeros((size, k, *arrays[0].shape[2:]), dtype=np.float32)
        start = 0
        for values in arrays:
            out[start : start + len(values), : values.shape[1]] = values
            start += len(values)
        return torch.as_tensor(out, device=stream.device)

    labels, path, envelope = [pack(a) for a in zip(*crops)]
    signal = torch.cat(signals) * observed[..., None]
    return Batch(signal, scan, labels, profile, g, path, envelope)
