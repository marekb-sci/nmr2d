"""Per-scan comparisons shared by the curve tables, viewer and PNGs."""

import csv
import warnings
from dataclasses import dataclass
from hashlib import sha256

from nmr_tracks.artifacts import write_assignments
from nmr_tracks.references import reference_pairs, stable_plane
from nmr_viewer.shifts import Grid, compare

ASSIGNMENT_FILES = ("assignments.csv", "shifts.csv")
REFERENCE_FILES = ("references.csv", "shifts.png")


@dataclass
class Comparison:
    summary: dict
    annotations: list
    references: list
    matches: list


def compare_tracks(result, tracks, annotations, targets, confidence, experiment=None):
    """Compare by frozen track ID. Later labels cannot change the starting list."""
    run = dict(
        experiment=experiment.name if experiment else "",
        protein=experiment.protein if experiment else "",
        profile=result.schedule.kind,
        control=experiment.control if experiment else False,
        start_c=experiment.start if experiment else None,
        hot_c=experiment.hot if experiment else None,
        hot_increment=result.hot_index,
    )
    refs = []
    if targets is not None:
        starts = {a["assignment"]: (a["h_ppm"], a["n_ppm"]) for a in annotations}
        ids = {a["assignment"]: a["track"] for a in annotations}
        refs = list(reference_pairs(result.spectrum, starts, targets))
        for ref in refs:
            ref["track"] = ids.get(ref["assignment"])
    grid = Grid.from_spectrum(result.spectrum)
    summary, matches = compare(run, tracks, refs, grid, "start_only", confidence)
    summary.update(
        confidence_threshold=confidence,
        listed=sum(a["status"] != "outside_window" for a in annotations),
        named=sum(a["status"] == "paired" for a in annotations),
        has_target=targets is not None,
    )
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
    return Comparison(summary, annotations, refs, matches)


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


def _file_digest(folder, names):
    digest = sha256()
    for name in names:
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def _clear_previous(folder, names, key):
    """Only retire an unchanged pair of outputs written by this predictor."""
    outputs = [folder / name for name in names]
    if not any(path.exists() for path in outputs):
        return
    viewer = folder / "index.html"
    if viewer.is_file() and all(path.is_file() for path in outputs):
        signature = f'"{key}":"{_file_digest(folder, names)}"'
        if signature in viewer.read_text(encoding="utf-8", errors="replace"):
            for path in outputs:
                path.unlink()
            return
    warnings.warn(
        f"Existing files {', '.join(names)} in {folder} left untouched. "
        "They do not belong to this prediction.",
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
    fig.savefig(folder / "keypoints.png")
    hashes = {}
    if lists:
        write_assignments(
            folder,
            tracks,
            comparison.annotations,
            comparison.summary["hot_increment"],
            spectrum.h_obs,
            spectrum.n_obs,
        )
        hashes["assignment_sha256"] = _file_digest(folder, ASSIGNMENT_FILES)
    else:
        _clear_previous(folder, ASSIGNMENT_FILES, "assignment_sha256")
    if comparison.summary["has_target"]:
        write_references(folder / "references.csv", comparison)
        fig = shift_plots.figure(comparison.summary, comparison.matches)
        fig.savefig(folder / "shifts.png")
        hashes["reference_sha256"] = _file_digest(folder, REFERENCE_FILES)
    else:
        _clear_previous(folder, REFERENCE_FILES, "reference_sha256")
    return hashes
