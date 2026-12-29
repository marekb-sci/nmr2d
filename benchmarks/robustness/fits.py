"""Common fit and retention choices for measured and simulated acquisitions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nmr_tracks import estimate
from nmr_tracks.artifacts import digest


@dataclass(frozen=True)
class Fit:
    detector: Path
    temporal: Path
    threshold: float | None = None
    points: int | None = None
    departure_ppm: tuple[float, float] | None = None
    residual_threshold: float | None = None
    adaptive_departure: bool = False
    line_correction: float | None = None
    refine_ramp: bool = False

    def settings(self):
        settings = {
            "detector": digest(self.detector),
            "temporal": digest(self.temporal),
            "threshold": self.threshold,
            "points": self.points,
        }
        if self.departure_ppm is not None:
            settings["departure_ppm"] = list(self.departure_ppm)
        if self.residual_threshold is not None:
            settings["residual_threshold"] = self.residual_threshold
        if self.adaptive_departure:
            settings["adaptive_departure"] = True
        if self.line_correction is not None:
            settings["line_correction"] = self.line_correction
        if self.refine_ramp:
            settings["refine_ramp"] = True
        return settings

    def __call__(self, spectrum, profile):
        result = estimate(
            spectrum,
            profile,
            weights=self.detector,
            trajectory_weights=self.temporal,
            flexible=True,
            position_points=self.points,
            departure_ppm=self.departure_ppm,
            score_threshold=self.threshold,
            residual_threshold=self.residual_threshold,
            adaptive_departure=self.adaptive_departure,
            line_correction=self.line_correction,
        )
        if self.refine_ramp:
            from .ramps import refit

            result = refit(result, spectrum)
        return result


def parameters(parser):
    parser.add_argument("--detector", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument(
        "--temporal", type=Path, default=Path("learning/temporal/trajectory.npz")
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--residual-threshold", type=float)
    parser.add_argument("--adaptive-departure", action="store_true")
    parser.add_argument("--line-correction", type=float)
    parser.add_argument("--refine-ramp", action="store_true")
    parser.add_argument("--points", type=int)
    parser.add_argument("--departure-ppm", nargs=2, type=float, metavar=("H", "N"))


def chosen(args):
    scales = tuple(args.departure_ppm) if args.departure_ppm is not None else None
    return Fit(
        args.detector,
        args.temporal,
        threshold=args.threshold,
        points=args.points,
        departure_ppm=scales,
        residual_threshold=args.residual_threshold,
        adaptive_departure=args.adaptive_departure,
        line_correction=args.line_correction,
        refine_ramp=args.refine_ramp,
    )


def evidence(result):
    """Record track quality after fitting, without using any reference or hidden row."""
    for i, peak in enumerate(result.peaks):
        height = float(np.mean(result.amplitudes[i]))
        noise = max(1.0, peak.relative_noise * height)
        yield dict(
            track=i + 1,
            score=float(peak.neural_score),
            detection_pass=peak.detection_pass,
            height=height,
            strength=peak.strength,
            noise=noise,
            support=peak.strength / noise,
        )


def policies(tracks):
    """Compare several final cuts at fixed model parameters and fitted trajectories."""
    score = np.array([t["score"] for t in tracks])
    support = np.array([t["support"] for t in tracks])
    standard = score > 0.5
    return {
        "standard": standard,
        "score40": score > 0.4,
        "score30": score > 0.3,
        "supported": standard | (support >= 40),
        "all": score > 0,
    }
