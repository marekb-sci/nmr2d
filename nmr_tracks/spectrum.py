"""Read NMRPipe intermediates with only the direct proton axis transformed."""

import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    """Complex 15N evolution, one row per quadrature pair, in noise units.

    Use pixels for 1H and native DFT bins relative to the carrier for 15N.
    Both parameters are then of order one per resolution element.
    """

    signal: np.ndarray
    h_left: float
    h_step: float
    n_carrier: float
    n_step: float
    n_sw: float
    delay: float
    noise: float = 1.0
    h_obs: float | None = None  # MHz, when available from an acquisition header
    n_obs: float | None = None
    mode: str | None = None
    # Keep the original direct axis when writing fitted spectra after cropping.
    h_offset: int = 0
    pipe_header: np.ndarray | None = field(default=None, repr=False)

    @property
    def t1(self):
        return (np.arange(len(self.signal)) + self.delay) / self.n_sw

    @property
    def phase(self):
        """Phase in radians per native 15N bin at each increment."""
        return 2 * np.pi * self.t1 * self.n_sw / len(self.signal)

    def proton(self, x):
        return self.h_left - x * self.h_step

    def nitrogen(self, f):
        return self.n_carrier + f * self.n_step

    def contains(self, point):
        h, n = point
        rows, cols = self.signal.shape
        return (
            self.proton(cols - 1) <= h <= self.h_left
            and abs(n - self.n_carrier) < rows * self.n_step / 2
        )

    def conventional(self, size=1024, *, remove_delay_first=False, first_point=0.5):
        """Reproduce the indirect cosine window, positive FT and phase."""
        n = len(self.signal)
        if size < n:
            raise ValueError("The Fourier grid is shorter than the acquisition")
        window = np.cos(np.linspace(0, np.pi / 2, n))
        z, delay = self.signal, self.delay
        if remove_delay_first:
            # The older PDZ scripts phase on the native grid before applying
            # the window and retain the full first point after this operation.
            angle = 2j * np.pi * delay * np.fft.fftfreq(n)
            z = np.fft.fft(np.fft.ifft(z, axis=0) * np.exp(angle[:, None]), axis=0)
            delay = 0
        else:
            window[0] *= first_point
        raw = np.fft.ifft(z * window[:, None], n=size, axis=0)
        freq = np.fft.fftfreq(size)
        phased = raw * np.exp(2j * np.pi * delay * freq[:, None])
        return np.fft.fftshift(phased.real, axes=0) * (size * self.noise)


def _quadrature(directory):
    script = directory / "fid.com"
    if script.is_file():
        text = script.read_text(encoding="latin-1")
        if re.search(r"-yMODE\s+Rance-Kay\b", text, re.IGNORECASE):
            return "rance-kay"
    if not (directory / "acqu2s").is_file():
        raise ValueError("Missing acquisition metadata. Specify the quadrature mode")
    text = (directory / "acqu2s").read_text(encoding="latin-1")
    mode = re.search(r"^##\$FnMODE=\s*(\d+)", text, re.MULTILINE)
    if mode and mode[1] in ("5", "6"):
        return "states" if mode[1] == "5" else "echo"
    raise ValueError("Expected States-TPPI or Echo-AntiEcho in acqu2s")


def _apply_mode(raw, mode):
    """Convert uncombined FT1 rows to the positive-absorption phase convention."""
    if mode == "states":
        signal = raw.signal.copy()
        signal[::2] *= -1  # -(-1)^j, with the remaining half dwell in t1
        return replace(raw, signal=signal, delay=0.5, mode=mode)
    if mode == "echo":
        return replace(raw, signal=raw.signal * 1j, mode=mode)
    if mode == "rance-kay":
        # var2pipe has already combined the Rance-Kay quadrature pairs.
        return replace(raw, mode=mode)
    raise ValueError(f"Unknown acquisition mode {mode!r}")


def _infer_mode(raw):
    """Pick the convention with the most positive, absorptive indirect peaks."""

    def score(spectrum):
        # Cubic weighting emphasizes strong lines over the noise floor. A
        # dispersive line has nearly equal positive and negative contributions.
        plane = spectrum.conventional(size=2 * len(spectrum.signal))
        cube = plane * plane * plane
        return cube.sum() / max(np.abs(cube).sum(), np.finfo(float).tiny)

    candidates = [_apply_mode(raw, mode) for mode in ("states", "echo", "rance-kay")]
    scores = [score(s) for s in candidates]
    best = int(np.argmax(scores))
    if scores[best] < 0.2 or scores[best] - sorted(scores)[-2] < 0.1:
        warnings.warn(
            "Ambiguous quadrature. Check the phase convention or supply --mode.",
            stacklevel=2,
        )
    return candidates[best]


def read_ft1(path, mode=None, h_range=(5.8, 11.5), *, carriers=None):
    """Read an untransposed, direct-real, indirect-complex test.ft1 file.

    NMRPipe stores 512 float32 header words followed by alternating real and
    imaginary rows. By default read nearby acquisition metadata. Use mode="auto"
    to infer the convention from positive HSQC lines in the FT1 alone.
    Override both carrier labels in ppm only for spectra
    acquired with common transmitter settings and re-referenced in processing.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "test.ft1"
    if path.stat().st_size % 4:
        raise ValueError(f"{path} contains an incomplete float32 word")
    words = np.fromfile(path, dtype="<f4")
    if len(words) < 512:
        raise ValueError(f"{path} lacks the NMRPipe header")
    if not np.isclose(words[2], 2.345):
        words = words.byteswap()
    head = words[:512].copy()
    if not np.isclose(head[2], 2.345) or head[9] != 2:
        raise ValueError(f"{path} is not a 2D NMRPipe file")
    if head[221] or head[222] or head[220] != 1 or head[56] != 1 or head[55]:
        raise ValueError("Expected real 1H columns and untransformed complex 15N pairs")

    if not all(float(head[k]).is_integer() for k in (99, 219)):
        raise ValueError("Invalid NMRPipe dimensions")
    if not np.isfinite(head[[66, 67, 101]]).all():
        raise ValueError("Invalid carrier or frequency origin")
    width, length = int(head[99]), int(head[219])
    if width < 8 or length < 8 or len(words) != 512 + 2 * width * length:
        raise ValueError("Payload size does not match the NMRPipe dimensions")
    if not np.all(np.isfinite(words[512:])):
        raise ValueError("Non-finite samples in the spectrum")
    h_sw, h_obs, n_sw, n_obs = map(float, head[[100, 119, 229, 218]])
    if not all(np.isfinite(v) and v > 0 for v in (h_sw, h_obs, n_sw, n_obs)):
        raise ValueError("Invalid spectral width or observation frequency")
    h_step = h_sw / h_obs / width
    # FDF2ORIG holds the frequency of the last column in Hz.
    h_axis = float(head[101]) / h_obs + h_step * np.arange(width - 1, -1, -1)
    n_carrier = float(head[67])
    if carriers is not None:
        if np.shape(carriers) != (2,) or not np.isfinite(carriers).all():
            raise ValueError("Expected finite 1H and 15N carrier labels in ppm")
        h_axis += float(carriers[0]) - float(head[66])
        n_carrier = float(carriers[1])
        head[66:68] = carriers
        head[101] = h_axis[-1] * h_obs
    left, right = h_range
    selected = np.flatnonzero((h_axis >= left) & (h_axis <= right))
    if len(selected) < 8:
        raise ValueError("Requested 1H range is too narrow or outside the spectrum")

    rows = words[512:].reshape(-1, width)
    z = rows[::2].astype(float) + 1j * rows[1::2]
    # The band away from solvent and amide peaks provides a noise scale.
    blank = (h_axis < 2) | (h_axis > 11.5)
    observed = z[np.any(z, axis=1)]
    if not len(observed):
        raise ValueError("No measured quadrature pairs in this file")
    background = observed[:, blank] if blank.any() else observed
    noise = np.median(np.abs(background)) / np.sqrt(2 * np.log(2))
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Cannot estimate noise from this acquisition")
    z = z[:, selected] / noise
    raw = Spectrum(
        np.ascontiguousarray(z),
        h_axis[selected[0]],
        h_step,
        n_carrier,
        n_sw / n_obs / length,
        n_sw,
        0.0,
        float(noise),
        h_obs=h_obs,
        n_obs=n_obs,
        h_offset=int(selected[0]),
        pipe_header=head,
    )
    if mode == "auto":
        return _infer_mode(raw)
    return _apply_mode(raw, mode or _quadrature(path.parent))


@dataclass(frozen=True)
class Calibration:
    """Relative direct-frequency gains and residual phase, inferred from the data."""

    ratio: float = 1.0
    phase: float = 0.0

    def apply(self, signal):
        side = np.sign(np.fft.fftfreq(signal.shape[1]))
        gain = self.ratio ** (-0.5 * side) * np.exp(1j * self.phase * side)
        return np.fft.ifft(np.fft.fft(signal, axis=1) * gain, axis=1)


def calibrate(signal):
    """Reduce spurious satellites from imbalanced quadrature and dispersion."""
    from scipy.optimize import minimize_scalar

    # A symmetric absorption line has equal power in both Fourier halves.
    # Skip j=0 because many peaks add in phase in the first quadrature pair.
    data = signal[1:]
    data = data[np.any(data, axis=1)]
    freq = np.fft.fftfreq(data.shape[1])
    ft = np.fft.fft(data, axis=1)
    positive = np.linalg.norm(ft[:, freq > 0])
    negative = np.linalg.norm(ft[:, freq < 0])
    ratio = np.clip(positive / max(negative, 1e-12), 0.6, 1.67)
    balanced = Calibration(ratio).apply(data)
    dispersion = np.fft.ifft(
        np.fft.fft(balanced, axis=1) * (-1j * np.sign(freq)), axis=1
    )

    def objective(phi):
        # A well phased spectrum concentrates power in fewer columns.
        z = balanced * np.cos(phi) - dispersion * np.sin(phi)
        power = np.abs(z) ** 2
        return -np.mean(np.mean(power**2, axis=1) / np.mean(power, axis=1) ** 2)

    result = minimize_scalar(objective, bounds=(-0.65, 0.65), method="bounded")
    return Calibration(float(ratio), float(result.x))
