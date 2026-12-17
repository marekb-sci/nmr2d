"""Compare fitted and reference displacements in Hz, one acquisition at a time."""

from dataclasses import dataclass

import numpy as np

from .evaluation import records
from .experiments import read_catalog
from .spectrum import read_ft1
from .validation import pair_within_gate

SCORE = 0.5
RMS_LIMIT = 4.0
MODES = ("filtered", "start_only")
REFERENCE = ("ref_h_start", "ref_n_start", "ref_h", "ref_n")
FITTED = ("h_start", "n_start", "h_hot", "n_hot")


def confidence_option(parser):
    parser.add_argument(
        "--confidence",
        type=float,
        default=SCORE,
        help=f"Keep fitted predictions with detector score strictly above this value (default {SCORE:g})",
    )


@dataclass(frozen=True)
class Grid:
    """Frequencies and pixel sizes of the full processed plane."""

    h_mhz: float
    n_mhz: float
    h_hz_per_pixel: float
    n_hz_per_pixel: float

    @classmethod
    def read(cls, experiment):
        s = read_ft1(experiment.path, carriers=experiment.carriers)
        return cls.from_spectrum(s)

    @classmethod
    def from_spectrum(cls, s):
        # All full-width FT2 files use a 1024-point indirect transform.
        return cls(s.h_obs, s.n_obs, s.h_step * s.h_obs, s.n_sw / 1024)

    @property
    def mhz(self):
        return np.array([self.h_mhz, self.n_mhz])

    @property
    def ppm_per_pixel(self):
        return np.array([self.h_hz_per_pixel, self.n_hz_per_pixel]) / self.mhz


def statistics(reference, predicted):
    """Use every plotted pair. Pearson's r needs variation on both axes."""
    if not len(reference):
        return None, None
    mae = float(np.mean(abs(predicted - reference)))
    if len(reference) < 2 or np.ptp(reference) == 0 or np.ptp(predicted) == 0:
        return mae, None
    return mae, float(np.corrcoef(reference, predicted)[0, 1])


def _positions(rows, fields):
    points = [[float(r[k]) for k in fields] for r in rows]
    return np.array(points).reshape(-1, 4)


def _start_matches(refs, peaks):
    """Preserve the exact assignments in the original validation table."""
    index = {p["track"]: i for i, p in enumerate(peaks)}
    left = [i for i, r in enumerate(refs) if r["track"]]
    return left, [index[refs[i]["track"]] for i in left]


def candidates(peaks, references, mode, confidence=SCORE):
    """Keep the same predictions and eligible GT in both kinds of plots."""
    if mode not in MODES:
        raise ValueError(f"Unknown matching mode {mode}")
    if not 0 <= confidence < 1:
        raise ValueError("Confidence must be in [0, 1)")
    refs = [
        r
        for r in references
        if r["status"] in ("within", "outside_tolerance", "unmatched")
    ]
    if mode == "filtered":
        peaks = [p for p in peaks if float(p["neural_score"]) > confidence]
    return peaks, refs


def match_endpoints(reference, fitted, grid):
    """Match (H start, N start, H hot, N hot) ppm pairs on the FT2 grid."""
    # RMS of the two Euclidean endpoint distances, in FT2 pixels.
    scale = np.sqrt(2) * RMS_LIMIT * np.tile(grid.ppm_per_pixel, 2)
    left, right, _ = pair_within_gate(reference, fitted, scale)
    return left, right


def compare(run, peaks, references, grid, mode, confidence=SCORE):
    """Match the start and end of heating, or replay the start-only evaluation."""
    peaks, refs = candidates(peaks, references, mode, confidence)
    gt = _positions(refs, REFERENCE)
    fit = _positions(peaks, FITTED)
    pixel = np.tile(grid.ppm_per_pixel, 2)
    if mode == "filtered":
        left, right = match_endpoints(gt, fit, grid)
    else:
        left, right = _start_matches(refs, peaks)
    error = (gt[left] - fit[right]) / pixel
    rms = np.linalg.norm(error, axis=1) / np.sqrt(2)
    actual = (gt[left, 2:] - gt[left, :2]) * grid.mhz
    predicted = (fit[right, 2:] - fit[right, :2]) * grid.mhz
    key = dict(
        experiment=run["experiment"],
        mode=mode,
        confidence_threshold=confidence if mode == "filtered" else None,
    )
    points = []
    for k, (i, j) in enumerate(zip(left, right, strict=True)):
        p = peaks[j]
        points.append(
            dict(
                **key,
                assignment=refs[i]["assignment"],
                track=int(p["track"]),
                start_assignment=p["assignment"],
                neural_score=float(p["neural_score"]),
                rms_pixels=rms[k],
                gt_n_hz=actual[k, 1],
                predicted_n_hz=predicted[k, 1],
                gt_h_hz=actual[k, 0],
                predicted_h_hz=predicted[k, 0],
            )
        )
    summary = dict(
        **key,
        protein=run["protein"],
        profile=run["profile"],
        control=run["control"],
        start_c=float(run["start_c"]) if run.get("start_c") is not None else None,
        hot_c=float(run["hot_c"]) if run.get("hot_c") is not None else None,
        hot_increment=int(run["hot_increment"]),
        eligible_gt=len(refs),
        predictions=len(peaks),
        matched=len(points),
        unmatched_gt=len(refs) - len(points),
        unmatched_predictions=len(peaks) - len(points),
        missing_labels=sum(
            r["status"] in ("missing_start", "missing_target") for r in references
        ),
        outside_window=sum(r["status"] == "outside_window" for r in references),
    )
    for i, nucleus in enumerate(("h", "n")):
        mae, r = statistics(actual[:, i], predicted[:, i])
        summary[f"{nucleus}_mae_hz"] = mae
        summary[f"{nucleus}_pearson_r"] = r
    return summary, points


def scan_tables(gb1, eth):
    """Read the temporal fits and the final reference list for each heating leg."""
    for folder, catalog in [(gb1, read_catalog("gb1.csv")), (eth, read_catalog())]:
        runs = {r["experiment"]: r for r in records(folder, "summary")}
        predictions = records(folder, "peaks")
        validation = records(folder, "validation")
        for exp in catalog:
            run = runs[exp.name]
            peaks = [p for p in predictions if p["experiment"] == exp.name]
            refs = [
                r
                for r in validation
                if r["experiment"] == exp.name and float(r["target_c"]) == exp.hot
            ]
            if len(peaks) != int(run["tracks"]) or not refs:
                raise ValueError(f"Incomplete tables for {exp.name}")
            yield exp, run, peaks, refs


def comparisons(gb1, eth, axes=None, confidence=SCORE):
    saved = {}
    if axes:
        for r in records(axes.parent, axes.stem):
            saved[r["experiment"]] = Grid(
                float(r["h_mhz"]),
                float(r["n_mhz"]),
                float(r["h_hz_per_pixel"]),
                float(r["n_hz_per_pixel"]),
            )
    for exp, run, peaks, refs in scan_tables(gb1, eth):
        grid = saved[exp.name] if axes else Grid.read(exp)
        for mode in MODES:
            summary, points = compare(run, peaks, refs, grid, mode, confidence)
            yield summary, points, grid
