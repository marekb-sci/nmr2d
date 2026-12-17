"""Check the supplied time series, independent synthetic comparison and real scans."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from nmr_learning.trajectory_benchmark import cases
from nmr_learning.trajectory_report import summary
from nmr_learning.transfer import aggregate
from nmr_tracks.evaluation import records
from nmr_tracks.experiments import GB1_ROOT, read_catalog

ROOT = Path("learning")


def test_full_spectrum_benchmark():
    rows = records(ROOT / "temporal", "benchmark")
    methods = {"endpoint", "flexible", "temporal", "temporal_refined"}
    by_case = defaultdict(list)
    for r in rows:
        key = (
            int(r["seed"]),
            r["curved"] == "True",
            r["missing"] == "True",
            float(r["delay"]),
        )
        by_case[key].append(r)
        t, p, h = (int(r[k]) for k in ("true", "predicted", "hits"))
        assert 0 <= int(r["height_hits"]) <= h <= int(r["interior_hits"]) <= min(t, p)
        assert float(r["f1"]) == pytest.approx(2 * h / (t + p))
        assert bool(r["gap_rms_n"]) == key[2]
    assert len(by_case) == 192
    for case in cases():
        key = tuple(case[k] for k in ("seed", "curved", "missing", "delay"))
        group = by_case[key]
        assert len(group) == len(methods)
        assert {r["method"] for r in group} == methods
        assert len({r["paired"] for r in group}) == 1
        assert all(r["profile"] == case["profile"] for r in group)
    saved = records(ROOT / "temporal", "summary")
    for expected, row in zip(summary(rows), saved, strict=True):
        for key, value in expected.items():
            if isinstance(value, float):
                assert float(row[key]) == pytest.approx(value, abs=1e-8)
            else:
                assert row[key] == (str(value) if value is not None else "")
    curved = {
        r["method"]: r for r in saved if r["group"] == "all" and r["curved"] == "True"
    }
    improved = curved["temporal_refined"]
    assert float(improved["f1"]) > float(curved["endpoint"]["f1"])
    for field in ("interior_rms_h", "interior_rms_n", "height_relative_rms"):
        assert float(improved[field]) < float(curved["endpoint"][field])


@pytest.mark.parametrize("data", ["gb1", "paths"])
def test_experimental_curves(data):
    root = ROOT / data
    catalog = read_catalog("gb1.csv", GB1_ROOT) if data == "gb1" else read_catalog()
    text = (root / "index.html").read_text()
    scans = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert [s["meta"]["experiment"] for s in scans] == [e.name for e in catalog]
    assert "Download track CSV" in text
    expected_count = 0
    tracks = {}
    for scan in scans:
        run = scan["meta"]
        assert run["method"] == "temporal_refined" and run["folds"] == 5
        assert len(scan["tracks"]) == run["tracks"]
        hot = run["hot_increment"]
        assert scan["g"][hot] == max(scan["g"])
        if run["profile"] == "cycle":
            assert 0 < hot < run["pairs"] - 1
        else:
            assert hot == run["pairs"] - 1
        expected_count += run["pairs"] * run["tracks"]
        for t in scan["tracks"]:
            tracks[run["experiment"], t["track"]] = t
            threshold = [
                run["score_threshold"],
                run["companion_threshold"],
                run["residual_threshold"],
            ]
            assert t["neural_score"] >= threshold[t["detection_pass"] - 1] - 1e-6
            assert len(t["network"]) == 3 and len(t["height"]) == run["pairs"]
            assert min(t["height"]) >= 0
            assert t["height_max"] == pytest.approx(max(t["height"]), abs=1e-5)
            for field in ("h", "n", "height"):
                assert t[field][0] == pytest.approx(t[field + "_start"], abs=1e-5)
                assert t[field][hot] == pytest.approx(t[field + "_hot"], abs=1e-5)
                assert t[field][-1] == pytest.approx(t[field + "_end"], abs=1e-5)
    with gzip.open(root / "trajectories.csv.gz", "rt") as stream:
        count = 0
        for r in csv.DictReader(stream):
            count += 1
            t = tracks[r["experiment"], int(r["track"])]
            j = int(r["increment"])
            assert r["assignment"] == t["assignment"]
            assert abs(float(r["h_ppm"]) - t["h"][j]) < 1e-6
            assert abs(float(r["n_ppm"]) - t["n"][j]) < 1e-6
            assert abs(float(r["height_noise_units"]) - t["height"][j]) < 1e-5
            assert abs(float(r["network_height"]) - t["network"][2][j]) < 1e-6
            assert bool(r["fold_rms_height"]) == (t["fold_recovery"] > 0)
    assert count == expected_count
    checks = records(root, "curve_checks")
    assert len(checks) == len(scans)
    for check, scan in zip(checks, scans, strict=True):
        run = scan["meta"]
        if run["control"]:
            assert int(check["control_eligible"]) == run["eligible"]
            assert 0 <= int(check["control_within_all_increments"]) <= run["within"]
        else:
            assert not check["control_within_all_increments"]


def test_intermediate_scores_use_first_heating_crossing():
    root = ROOT / "paths"
    text = (root / "index.html").read_text()
    scans = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    index = {s["meta"]["experiment"]: s for s in scans}
    for r in records(root, "validation"):
        scan = index[r["experiment"]]
        run = scan["meta"]
        if not r["predicted_h"] or float(r["target_c"]) == run["hot_c"]:
            continue
        t = scan["tracks"][int(r["track"]) - 1]
        stop = run["hot_increment"] + 1
        frac = (float(r["target_c"]) - run["start_c"]) / (run["hot_c"] - run["start_c"])
        for axis in ("h", "n"):
            expected = np.interp(frac, scan["g"][:stop], t[axis][:stop])
            assert float(r["predicted_" + axis]) == pytest.approx(expected, abs=1e-6)


def test_experimental_transfer_uses_same_cases_and_masks():
    rows = records(ROOT / "temporal", "transfer")
    groups = records(ROOT / "temporal", "transfer_groups")
    primary = {
        row["experiment"]: row
        for folder in ("gb1", "paths")
        for row in records(ROOT / folder, "summary")
    }
    methods = {"analytical", "endpoint", "flexible", "temporal", "temporal_refined"}
    assert len(rows) == len(primary) * len(methods)
    assert {(row["experiment"], row["method"]) for row in rows} == {
        (scan, method) for scan in primary for method in methods
    }
    for row in rows:
        original = primary[row["experiment"]]
        assert row["eligible"] == original["eligible"]
        assert row["control"] == original["control"]
        assert np.isfinite(float(row["moving_score"]))
        if row["method"] == "temporal_refined":
            assert row["tracks"] == original["tracks"]
            assert row["within"] == original["within"]
            assert float(row["moving_score"]) == pytest.approx(
                float(original["moving_score"]), abs=1e-8
            )
    for expected, actual in zip(aggregate(rows), groups, strict=True):
        for key, value in expected.items():
            assert actual[key] == str(value)
