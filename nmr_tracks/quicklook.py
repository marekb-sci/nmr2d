"""Per-scan comparisons shared by the curve tables, viewer and PNGs."""

import csv
import warnings
from dataclasses import dataclass
from hashlib import sha256

from .references import reference_pairs, stable_plane
from .shifts import Grid, compare


@dataclass
class Comparison:
    summary: dict
    references: list
    matches: list


def match_tracks(result, tracks, starts, targets, confidence, experiment=None):
    """Match only after filtering. Every retained fit keeps its original track ID."""
    run = dict(
        experiment=experiment.name if experiment else "",
        protein=experiment.protein if experiment else "",
        profile=result.schedule.kind,
        control=experiment.control if experiment else False,
        start_c=experiment.start if experiment else None,
        hot_c=experiment.hot if experiment else None,
        hot_increment=result.hot_index,
    )
    refs = list(reference_pairs(result.spectrum, starts, targets))
    grid = Grid.from_spectrum(result.spectrum)
    summary, matches = compare(run, tracks, refs, grid, "filtered", confidence)
    by_track = {p["track"]: p["assignment"] for p in matches}
    for track in tracks:
        label = by_track.get(track["track"], "")
        track["assignment"] = label
        track["refs"] = [[0, *starts[label]], [1, *targets[label]]] if label else []
    by_name = {r["assignment"]: r for r in refs}
    for point in matches:
        ref = by_name[point["assignment"]]
        ref.update(status="matched", track=point["track"])
        for key in (
            "rms_pixels",
            "gt_n_hz",
            "predicted_n_hz",
            "gt_h_hz",
            "predicted_h_hz",
        ):
            ref[key] = point[key]
    return Comparison(summary, refs, matches)


def write_references(path, comparison):
    """Keep excluded and missed list entries alongside the plotted pairs."""
    fields = [
        "assignment",
        "status",
        "track",
        "ref_h_start",
        "ref_n_start",
        "ref_h",
        "ref_n",
        "rms_pixels",
        "gt_n_hz",
        "predicted_n_hz",
        "gt_h_hz",
        "predicted_h_hz",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison.references)


def _save_png(fig, path):
    from matplotlib import pyplot as plt

    try:
        fig.savefig(path)
    finally:
        plt.close(fig)


def _reference_digest(folder):
    digest = sha256()
    for name in ("references.csv", "shifts.png"):
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def _clear_previous_comparison(folder):
    """Only retire an unchanged pair of outputs written by this predictor."""
    outputs = [folder / "references.csv", folder / "shifts.png"]
    if not any(path.exists() for path in outputs):
        return
    viewer = folder / "index.html"
    if viewer.is_file() and all(path.is_file() for path in outputs):
        signature = f'"reference_sha256":"{_reference_digest(folder)}"'
        if signature in viewer.read_text(encoding="utf-8", errors="replace"):
            for path in outputs:
                path.unlink()
            return
    warnings.warn(
        f"Existing reference files in {folder} left untouched. "
        "They do not belong to this prediction without peak lists.",
        stacklevel=2,
    )


def save(folder, spectrum, tracks, comparison, *, lists, experiment=None):
    """Always use the measured FT1 for contours, including prediction-only runs."""
    from . import keypoint_plots, shift_plots

    plane = stable_plane(
        spectrum,
        first_point=experiment.first_point if experiment else 0.5,
        remove_delay_first=(
            experiment is not None
            and experiment.protein == "PDZ"
            and spectrum.delay > 0
        ),
    )
    fig = keypoint_plots.trajectory_figure(plane, tracks, comparison, lists)
    _save_png(fig, folder / "keypoints.png")
    if lists:
        write_references(folder / "references.csv", comparison)
        fig = shift_plots.figure(comparison.summary, comparison.matches)
        _save_png(fig, folder / "shifts.png")
        return _reference_digest(folder)
    _clear_previous_comparison(folder)
    return None
