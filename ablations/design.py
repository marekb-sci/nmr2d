"""Declare the study here. Each comparison changes exactly one named factor."""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Fit:
    trajectory: str
    temporal: bool
    detector: str = "neural"
    optimization: str = "full"
    position_points: int | None = None
    retrained: bool = False
    features: str = "full"
    detector_width: int = 64
    temporal_width: int = 64

    def flags(self):
        """Use the same prediction interface as the end user."""
        args = ["--trajectory", self.trajectory, "--amplitude", "variable"]
        if self.detector == "analytical":
            args.append("--physics")
        elif self.trajectory == "curved" and not self.temporal:
            args.append("--no-temporal")
        if self.optimization == "off":
            args.append("--neural-only")
        if self.optimization == "fixed":
            args.append("--fixed-candidates")
        if self.position_points is not None:
            args.extend(["--position-points", str(self.position_points)])
        return args


LINEAR = Fit("linear", temporal=False)
CURVED = Fit("curved", temporal=True)
SPLINE = replace(CURVED, temporal=False)
# The architecture studies need a matched retraining of the baseline.
MATCHED = replace(CURVED, retrained=True)

FITS = {
    "linear": LINEAR,
    "linear-direct": replace(LINEAR, optimization="off"),
    "linear-fixed": replace(LINEAR, optimization="fixed"),
    "linear-analytical": replace(LINEAR, detector="analytical"),
    "curved": CURVED,
    "curved-direct": replace(CURVED, optimization="off"),
    "curved-fixed": replace(CURVED, optimization="fixed"),
    "curved-spline": SPLINE,
    "curved-analytical": replace(SPLINE, detector="analytical"),
    "curved-k6": replace(CURVED, position_points=6),
    "curved-k24": replace(CURVED, position_points=24),
    "matched": MATCHED,
    "no-moments": replace(MATCHED, features="no-moments"),
    "no-chirps": replace(MATCHED, features="no-chirps"),
    "no-metadata": replace(MATCHED, features="no-metadata"),
    "detector-32": replace(MATCHED, detector_width=32),
    "temporal-32": replace(MATCHED, temporal_width=32),
}

# The effect is always the second model minus the first.
STUDIES = {
    "optimization": [
        ("linear-direct", "linear-fixed"),
        ("linear-direct", "linear"),
        ("curved-direct", "curved-fixed"),
        ("curved-direct", "curved"),
    ],
    "detector": [
        ("linear-analytical", "linear"),
        ("curved-analytical", "curved-spline"),
    ],
    "temporal": [("curved-spline", "curved")],
    "points": [("curved", "curved-k6"), ("curved", "curved-k24")],
    "features": [
        ("no-moments", "matched"),
        ("no-chirps", "matched"),
        ("no-metadata", "matched"),
    ],
    "size": [("detector-32", "matched"), ("temporal-32", "matched")],
}


def comparisons(studies):
    """Expand selected families and guard against accidentally confounded pairs."""
    for study in dict.fromkeys(studies):
        for before, after in STUDIES[study]:
            a, b = asdict(FITS[before]), asdict(FITS[after])
            changes = [k for k in a if a[k] != b[k]]
            if len(changes) != 1 or "retrained" in changes:
                raise ValueError(f"{before} and {after} differ in {changes}")
            yield dict(study=study, factor=changes[0], before=before, after=after)


def models(pairs):
    """Shared baselines run once even when several studies need them."""
    return {r[k]: FITS[r[k]] for r in pairs for k in ("before", "after")}
