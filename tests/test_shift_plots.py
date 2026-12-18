"""Verify the Hz axes, match masks, plotted statistics and saved gallery."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from local_data import requires
from scipy.stats import pearsonr

from nmr_tracks.artifacts import read_csv
from nmr_tracks.experiments import read_catalog
from nmr_tracks.scoring import statistics
from nmr_viewer.shifts import Grid, compare

ROOT = Path("runs/publication/curved-variable")
RUN = dict(
    experiment="GB1/test",
    protein="GB1",
    profile="cycle",
    control="False",
    start_c="25",
    hot_c="30",
    hot_increment="31",
)


def _track(number, start, hot, score):
    return dict(
        track=str(number),
        assignment="",
        neural_score=score,
        h_start=start,
        h_hot=hot,
        h_end=0,
        n_start=0,
        n_hot=0,
    )


def _reference(name, start, hot):
    return dict(
        assignment=name,
        track="",
        status="unmatched",
        ref_h_start=start,
        ref_h=hot,
        ref_n_start=0,
        ref_n=0,
    )


def test_matching_uses_strict_score_both_coordinates_and_one_to_one_pairs():
    grid = Grid(2, 1, 2, 1)
    refs = [_reference("A", 0, 1), _reference("B", 20, 23)]
    peaks = [
        _track(1, 0, 1, 0.5),  # Exactly on the score cutoff.
        _track(2, 4, 5, 0.51),  # Exactly four pixels away at both ends.
        _track(3, 20, 29, 0.92),  # Good start but over four pixels RMS.
        _track(4, 0, 1, 0.93),
    ]
    peaks[-1]["n_hot"] = 6
    counts, points = compare(RUN, peaks, refs, grid, "retrospective")
    assert counts["predictions"] == 3 and counts["matched"] == 1
    assert counts["unmatched_predictions"] == 2 and counts["unmatched_gt"] == 1
    assert counts["h_pearson_r"] is None
    assert points[0]["track"] == 2
    assert points[0]["rms_pixels"] == pytest.approx(4.0)
    assert points[0]["gt_h_hz"] == points[0]["predicted_h_hz"] == 2
    counts, points = compare(RUN, peaks, refs, grid, "retrospective", confidence=0.9)
    assert counts["predictions"] == 2 and not points

    refs.append(_reference("C", 4, 5))
    counts, points = compare(RUN, peaks, refs, grid, "retrospective")
    assert counts["matched"] == 1 and points[0]["assignment"] == "C"
    counts, points = compare(RUN, peaks[:1], refs, grid, "retrospective")
    assert not points and counts["h_mae_hz"] is None


def test_pearson_is_signed_and_undefined_for_constant_data():
    a = np.array([3, 6, 9])
    assert statistics(a, 12 - a) == pytest.approx((4, -1))
    assert statistics(a, np.zeros(3)) == (6, None)
    assert statistics(np.zeros(3), a) == (6, None)
    assert statistics([], []) == (None, None)


def test_gallery_is_self_contained_and_the_default_replays_pairing(gallery_run):
    root = gallery_run / "galleries/shifts"
    text = (root / "index.html").read_text()
    assert text.index('value="start_only"') < text.index('value="retrospective"')
    panels = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert [s["mode"] for s in panels] == ["start_only", "retrospective"]
    for row in panels:
        image = (root / row["png"]).read_bytes()
        assert base64.b64decode(row["image"]) == image
        assert (root / row["pdf"]).read_bytes().startswith(b"%PDF-")
        assert len(row["targets"]) == 2 * len(row["points"])
        assert all(0 <= v <= 1 for _, x, y in row["targets"] for v in (x, y))
    assigned = {
        r["assignment"]: int(r["track"])
        for r in read_csv(gallery_run / "evaluation/comparisons.csv")
        if r["status"] == "within"
    }
    assert {p["assignment"]: p["track"] for p in panels[0]["points"]} == assigned
    assert all(p["neural_score"] is None for p in panels[0]["points"])


@requires(ROOT / "galleries/shifts/axes.csv", "data/ETH", "data/GB1")
def test_axis_calibration_against_full_width_ft2_headers():
    catalog = read_catalog() + read_catalog("gb1.csv")
    axes = read_csv(ROOT / "galleries/shifts/axes.csv")
    assert [r["experiment"] for r in axes] == [e.name for e in catalog]
    for exp, row in zip(catalog, axes, strict=True):
        sizes = []
        for path in exp.path.glob("*.ft2"):
            header = np.fromfile(path, dtype="<f4", count=512)
            dims = (int(header[99]), int(header[219]))
            sizes.append(dims[::-1] if header[221] else dims)
        assert (2048, 1024) in sizes
        h = np.fromfile(exp.path / "test.ft1", dtype="<f4", count=512)
        assert float(row["h_mhz"]) == h[119]
        assert float(row["n_mhz"]) == h[218]
        assert float(row["h_hz_per_pixel"]) == h[100] / 2048
        assert float(row["n_hz_per_pixel"]) == h[229] / 1024


@requires(ROOT / "galleries/shifts/summary.csv", ROOT / "evaluation/summary.csv")
def test_all_displacements_and_correlations_against_frozen_assignments():
    root = ROOT / "galleries/shifts"
    pairs = read_csv(root / "matches.csv")
    rows = read_csv(root / "summary.csv")
    assert len(rows) == 80
    scores = {
        row["experiment"]: row
        for row in read_csv(ROOT / "evaluation/summary.csv")
        if row["target"] != "intermediate"
    }
    assert len(scores) == 40
    assert sum(int(s["matched"]) for s in rows) == len(pairs)
    for row in rows:
        mode = row["mode"]
        data = [
            p
            for p in pairs
            if p["mode"] == mode and p["experiment"] == row["experiment"]
        ]
        score = scores[row["experiment"]]
        assert len(data) == int(row["matched"])
        assert len({p["track"] for p in data}) == len(data)
        assert len({p["assignment"] for p in data}) == len(data)
        assert len(data) + int(row["unmatched_gt"]) == int(score["eligible"])
        assert len(data) + int(row["unmatched_predictions"]) == int(row["predictions"])
        if mode == "start_only":
            assert row["predictions"] == score["tracks"]
            assert row["matched"] == score["assigned"]
            assert all(p["assignment"] == p["start_assignment"] for p in data)
        else:
            assert mode == "retrospective"
            assert all(
                float(p["rms_pixels"]) <= 4 and float(p["neural_score"]) > 0.5
                for p in data
            )
        for key in ("h", "n"):
            gt = np.array([float(p[f"gt_{key}_hz"]) for p in data])
            fit = np.array([float(p[f"predicted_{key}_hz"]) for p in data])
            assert float(row[f"{key}_mae_hz"]) == pytest.approx(abs(gt - fit).mean())
            r = row[f"{key}_pearson_r"]
            if np.ptp(gt):
                assert float(r) == pytest.approx(pearsonr(gt, fit).statistic)
            else:
                assert not r
            if mode == "start_only":
                for metric in ("mae_hz", "pearson_r"):
                    assert row[f"{key}_{metric}"] == score[f"{key}_{metric}"]
