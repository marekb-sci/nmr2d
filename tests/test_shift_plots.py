"""Verify the Hz axes, match masks, plotted statistics and saved gallery."""

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import pearsonr

from nmr_tracks.evaluation import records
from nmr_tracks.experiments import read_catalog
from nmr_tracks.shifts import Grid, compare, comparisons, statistics

ROOT = Path("learning/shifts")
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
    counts, points = compare(RUN, peaks, refs, grid, "filtered")
    assert counts["predictions"] == 3 and counts["matched"] == 1
    assert counts["unmatched_predictions"] == 2 and counts["unmatched_gt"] == 1
    assert counts["h_pearson_r"] is None
    assert points[0]["track"] == 2
    assert points[0]["rms_pixels"] == pytest.approx(4.0)
    assert points[0]["gt_h_hz"] == points[0]["predicted_h_hz"] == 2
    counts, points = compare(RUN, peaks, refs, grid, "filtered", confidence=0.9)
    assert counts["predictions"] == 2 and not points

    refs.append(_reference("C", 4, 5))
    counts, points = compare(RUN, peaks, refs, grid, "filtered")
    assert counts["matched"] == 1 and points[0]["assignment"] == "C"
    counts, points = compare(RUN, peaks[:1], refs, grid, "filtered")
    assert not points and counts["h_mae_hz"] is None


def test_pearson_is_signed_and_undefined_for_constant_data():
    a = np.array([3, 6, 9])
    assert statistics(a, 12 - a) == pytest.approx((4, -1))
    assert statistics(a, np.zeros(3)) == (6, None)
    assert statistics(np.zeros(3), a) == (6, None)
    assert statistics([], []) == (None, None)


def test_axis_calibration_against_full_width_ft2_headers():
    catalog = read_catalog("gb1.csv") + read_catalog()
    axes = records(ROOT, "axes")
    assert [r["experiment"] for r in axes] == [e.name for e in catalog]
    if not all(e.path.is_dir() for e in catalog):
        pytest.skip("Full experimental data not installed")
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


def test_all_displacements_and_correlations_against_original_tables():
    rows = records(ROOT, "summary")
    pairs = records(ROOT, "matches")
    assert len(rows) == 80
    assert len({(s["experiment"], s["mode"]) for s in rows}) == len(rows)
    assert sum(int(s["matched"]) for s in rows) == len(pairs)
    for folder in (Path("learning/gb1"), Path("learning/paths")):
        runs = records(folder, "summary")
        tracks = {(r["experiment"], r["track"]): r for r in records(folder, "peaks")}
        labels = {
            (r["experiment"], r["target_c"], r["assignment"]): r
            for r in records(folder, "validation")
        }
        axes = {r["experiment"]: r for r in records(ROOT, "axes")}
        for run in runs:
            name = run["experiment"]
            both = [r for r in rows if r["experiment"] == name]
            assert {r["mode"] for r in both} == {"filtered", "start_only"}
            for summary in both:
                mode = summary["mode"]
                data = [
                    p for p in pairs if p["experiment"] == name and p["mode"] == mode
                ]
                assert len(data) == int(summary["matched"])
                assert len({p["track"] for p in data}) == len(data)
                assert len({p["assignment"] for p in data}) == len(data)
                assert len(data) + int(summary["unmatched_gt"]) == int(run["eligible"])
                assert len(data) + int(summary["unmatched_predictions"]) == int(
                    summary["predictions"]
                )
                if mode == "start_only":
                    assert len(data) == int(run["assigned"])
                    assert summary["predictions"] == run["tracks"]
                for p in data:
                    track = tracks[name, p["track"]]
                    ref = labels[name, run["hot_c"], p["assignment"]]
                    if mode == "filtered":
                        assert float(track["neural_score"]) > 0.5
                        assert float(p["rms_pixels"]) <= 4
                    else:
                        assert track["assignment"] == ref["assignment"]
                    distances = []
                    for axis in ("n", "h"):
                        mhz = float(axes[name][axis + "_mhz"])
                        hz = float(axes[name][axis + "_hz_per_pixel"])
                        gt = np.array(
                            [
                                float(ref["ref_" + axis + suffix])
                                for suffix in ("_start", "")
                            ]
                        )
                        fit = np.array(
                            [
                                float(track[axis + suffix])
                                for suffix in ("_start", "_hot")
                            ]
                        )
                        distances.extend((fit - gt) * mhz / hz)
                        assert float(p[f"gt_{axis}_hz"]) == pytest.approx(
                            (gt[1] - gt[0]) * mhz
                        )
                        assert float(p[f"predicted_{axis}_hz"]) == pytest.approx(
                            (fit[1] - fit[0]) * mhz
                        )
                    assert float(p["rms_pixels"]) == pytest.approx(
                        np.sqrt(np.dot(distances, distances) / 2)
                    )
                for key in ("n", "h"):
                    x = np.array([float(p[f"gt_{key}_hz"]) for p in data])
                    y = np.array([float(p[f"predicted_{key}_hz"]) for p in data])
                    assert float(summary[f"{key}_mae_hz"]) == pytest.approx(
                        abs(y - x).mean()
                    )
                    coefficient = summary[f"{key}_pearson_r"]
                    if run["control"] == "True":
                        assert not x.any() and not coefficient
                    else:
                        assert float(coefficient) == pytest.approx(
                            pearsonr(x, y).statistic
                        )


def test_offline_gallery_reproduces_both_sets_without_raw_data():
    html = (ROOT / "index.html").read_text()
    scans = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    expected = {
        (s["experiment"], s["mode"]): (s, p)
        for s, p, _ in comparisons(
            Path("learning/gb1"), Path("learning/paths"), ROOT / "axes.csv"
        )
    }
    assert len(scans) == len(expected) == 80
    for s in scans:
        summary, points = expected[s["experiment"], s["mode"]]
        assert all(s[k] == v for k, v in summary.items())
        assert s["points"] == points
        assert len(s["targets"]) == len(points) * 2
        assert all(0 < x < 1 and 0 < y < 1 for _, x, y in s["targets"])
        image = (ROOT / s["png"]).read_bytes()
        assert base64.b64decode(s["image"]) == image
        assert struct.unpack(">II", image[16:24]) == (2160, 990)
        assert (ROOT / s["pdf"]).is_file() and 1 <= s["page"] <= 40
