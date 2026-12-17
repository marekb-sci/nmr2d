"""Audit the delivered scientific results without refitting all experiments."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nmr_tracks.evaluation import records
from nmr_tracks.experiments import read_catalog


@pytest.fixture(params=["results", "learning/direct", "learning/refined"])
def folder(request):
    path = Path(request.param)
    if not (path / "summary.csv").exists():
        pytest.skip("ETH batch results not installed")
    return path


def test_reference_denominators_and_blind_predictions(folder):
    runs = {r["experiment"]: r for r in records(folder, "summary")}
    peaks = {(r["experiment"], r["track"]): r for r in records(folder, "peaks")}
    endpoint = Counter()
    hits = Counter()
    assigned = set()
    for r in records(folder, "validation"):
        key = r["experiment"]
        run = runs[key]
        if r["status"] in ["outside_window", "missing_start", "missing_target"]:
            continue
        temp = float(r["target_c"])
        hot = float(run["hot_c"])
        if temp == hot:
            endpoint[key] += 1
        if r["status"] == "unmatched":
            assert not r["track"] and not r["predicted_h"]
            continue
        start = float(run["start_c"])
        g = (temp - start) / (hot - start) if hot != start else 1
        peak = peaks[key, r["track"]]
        assert peak["assignment"] == r["assignment"]
        assert (key, r["track"], temp) not in assigned
        assigned.add((key, r["track"], temp))
        for axis in ("h", "n"):
            x0 = float(peak[axis + "_start"])
            xt = x0 + g * float(peak["delta_" + axis])
            assert abs(float(r["predicted_" + axis]) - xt) < 3e-8
            assert abs(float(r["err_" + axis]) - (xt - float(r["ref_" + axis]))) < 3e-8
        hit = abs(float(r["err_h"])) <= 0.02 and abs(float(r["err_n"])) <= 0.15
        assert (r["status"] == "within") == hit
        if temp == hot and hit:
            hits[key] += 1
    for name, run in runs.items():
        assert endpoint[name] == int(run["eligible"])
        assert hits[name] == int(run["within"])


def test_viewer_data_and_aggregate(folder):
    runs = records(folder, "summary")
    assert len(runs) == len(read_catalog())
    text = (folder / "index.html").read_text(encoding="utf-8")
    panels = json.loads(
        text.split('<script id="data" type="application/json">')[1].split("</script>")[
            0
        ]
    )
    for run, panel in zip(runs, panels, strict=True):
        assert panel["meta"]["experiment"] == run["experiment"]
        assert len(panel["tracks"]) == int(run["tracks"])
        assert len(panel["g"]) == len(panel["t1"]) == int(run["pairs"])
        assert sum(bool(t["assignment"]) for t in panel["tracks"]) == int(run["named"])
        if run["control"] == "True":
            assert len(panel["contours"]) == 4
            assert all(panel["contours"])
            for level in panel["contours"]:
                assert all(len(path) >= 4 and len(path) % 2 == 0 for path in level)
        else:
            assert "contours" not in panel
            both = sum(
                not t["assignment"] and t["stable_start"] and t["stable_hot"]
                for t in panel["tracks"]
            )
            assert both == int(run["unnamed_both"])
        for t in panel["tracks"]:
            if "rms" in t:
                assert np.shape(t["rms"]) == (2, len(panel["g"]))
                assert np.isfinite(t["rms"]).all()
    changing = [r for r in runs if r["control"] == "False"]
    groups = {g["group"]: g for g in records(folder, "groups")}
    for key in ["tracks", "named", "eligible", "assigned", "within"]:
        assert int(groups["changing"][key]) == sum(int(run[key]) for run in changing)
    if folder == Path("results"):
        assert all(
            float(r["moving_score"]) > float(r["stationary_score"]) for r in changing
        )
    else:
        method = "neural" if folder.name == "direct" else "neural_refined"
        assert all(r["method"] == method and int(r["folds"]) == 5 for r in runs)
        for panel in panels:
            for track in panel["tracks"]:
                key = (
                    "residual_threshold"
                    if track.get("detection_pass") == 2
                    else "score_threshold"
                )
                assert panel["meta"][key] - 1e-6 <= track["neural_score"] <= 1
        average = np.mean([float(r["moving_score"]) for r in changing])
        assert abs(average - float(groups["changing"]["mean_moving_score"])) < 1e-7


def test_every_trajectory_sample(folder):
    runs = {r["experiment"]: r for r in records(folder, "summary")}
    increments = {
        (r["experiment"], r["increment"]): r for r in records(folder, "increments")
    }
    peaks = {(r["experiment"], r["track"]): r for r in records(folder, "peaks")}
    counts = Counter()
    with gzip.open(folder / "trajectories.csv.gz", "rt", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            exp = r["experiment"]
            run = runs[exp]
            key = exp, r["track"]
            step = increments[exp, r["increment"]]
            peak = peaks[key]
            assert counts[key] == int(r["increment"])
            assert r["assignment"] == peak["assignment"]
            assert r["nominal_c"] == step["nominal_c"]
            assert r["t1_s"] == step["t1_s"]
            g = float(step["fraction"])
            for axis in ("h", "n"):
                x = float(peak[axis + "_start"]) + g * float(peak["delta_" + axis])
                assert abs(float(r[axis + "_ppm"]) - x) < 4e-8
            drift = float(run["h_drift_ppb"]) * 0.001 * (float(r["nominal_c"]) - 25)
            assert abs(float(r["h_ppm"]) - float(r["h_corrected_ppm"]) - drift) < 3e-8
            assert float(r["height_noise_units"]) >= 0
            if float(peak["fold_recovery"]):
                assert float(r["fold_rms_h_ppm"]) >= 0
                assert float(r["fold_rms_n_ppm"]) >= 0
            else:
                assert not r["fold_rms_h_ppm"] and not r["fold_rms_n_ppm"]
            counts[key] += 1
    assert counts == {k: int(runs[k[0]]["pairs"]) for k in peaks}


def test_between_scan_repeatability(folder):
    runs = {r["experiment"]: r for r in records(folder, "summary")}
    peaks = records(folder, "peaks")
    for row in records(folder, "repeatability"):
        subset = [
            p
            for p in peaks
            if p["assignment"] == row["assignment"]
            and all(
                runs[p["experiment"]][k] == row[k]
                for k in ("protein", "start_c", "hot_c")
            )
        ]
        assert len(subset) == int(row["matched"]) >= 2
        assert int(row["scans"]) >= len(subset)
        assert int(row["unflagged"]) == sum(not p["flags"] for p in subset)
        for axis in ("h", "n"):
            values = np.array([float(p["delta_" + axis]) for p in subset])
            median = np.median(values)
            assert abs(float(row["median_delta_" + axis]) - median) < 1e-8
            assert (
                abs(float(row["mad_delta_" + axis]) - np.median(abs(values - median)))
                < 1e-8
            )
            assert abs(float(row["range_delta_" + axis]) - np.ptp(values)) < 1e-8
