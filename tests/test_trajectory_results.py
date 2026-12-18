"""Independent checks for the benchmark design and its public numerical tables."""

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from local_data import requires

from benchmarks import experimental, tables
from nmr_tracks.artifacts import read_csv

TABLES = Path("docs/results")
ROOT = Path("runs/publication")


@pytest.mark.parametrize("physics_only", [True, False])
def test_experiments_use_the_public_steps_in_order(monkeypatch, tmp_path, physics_only):
    commands = []

    def record(args, *, env, check):
        assert check and env["OMP_NUM_THREADS"] == "1"
        commands.append(args[1:])

    monkeypatch.setattr(experimental.subprocess, "run", record)
    experimental.run(tmp_path, 3, physics_only=physics_only)
    assert len(commands) == (6 if physics_only else 18)
    seen = set()
    for predict, pair, evaluate in zip(*[iter(commands)] * 3, strict=True):
        assert [predict[0], pair[0], evaluate[0]] == [
            "predict.py",
            "pair.py",
            "evaluate.py",
        ]
        assert "--gt" not in predict and "--start-list" not in predict
        assert predict.count("--catalog") == 2
        raw = predict[predict.index("--out") + 1]
        assert pair[1:] == [raw, "--out", raw.parent / "paired"]
        assert evaluate[1:] == [pair[-1], "--out", raw.parent / "evaluation"]
        physics = "--physics" in predict
        assert not physics_only or physics
        trajectory = predict[predict.index("--trajectory") + 1]
        height = predict[predict.index("--amplitude") + 1]
        assert not physics or height == "variable"
        assert (
            raw.parent.name
            == ("physics-" if physics else "") + trajectory + "-" + height
        )
        seen.add(raw.parent)
    assert len(seen) == len(commands) // 3


@pytest.mark.parametrize("shape", ["linear", "curved"])
def test_analytical_results_use_the_same_data_and_label_sets(shape):
    baseline = [
        r for r in read_csv(TABLES / "analytical.csv") if r["trajectory"] == shape
    ]
    controls = [
        r
        for r in read_csv(TABLES / "scans.csv")
        if r["trajectory"] == shape and r["amplitude"] == "variable"
    ]
    assert len(baseline) == len(controls) == 70
    fields = (
        "experiment",
        "target",
        "target_c",
        "fraction",
        "pairs",
        "gt_sha256",
        "start_sha256",
        "eligible",
        "outside_window",
        "missing_start",
        "missing_target",
    )
    for a, b in zip(baseline, controls, strict=True):
        assert all(a[k] == b[k] for k in fields)
        assert a["amplitude"] == "variable" and not a["confidence"]
        assert a["method"] == ("physics" if shape == "linear" else "physics_flexible")
        assert int(a["within"]) + int(a["outside_tolerance"]) + int(
            a["unmatched"]
        ) == int(a["eligible"])
    expected = (1365, 1699, 938) if shape == "linear" else (1251, 1575, 868)
    for target, hits in zip(
        ("endpoint", "intermediate", "control"), expected, strict=True
    ):
        assert sum(int(r["within"]) for r in baseline if r["target"] == target) == hits


def test_simulation_pairs_layout_seeds_across_all_six_fit_settings():
    rows = read_csv(TABLES / "synthetic-scans.csv")
    grouped = defaultdict(list)
    for r in rows:
        key = (int(r["seed"]), r["curved"], r["amplitude"], r["missing"], r["delay"])
        grouped[key].append(r)
    assert len(grouped) == 384
    expected = set(product(("linear", "spline", "temporal"), ("constant", "variable")))
    for members in grouped.values():
        assert len(members) == len(expected)
        assert {(r["fit"], r["fit_amplitude"]) for r in members} == expected
        assert (
            len({(r["n"], r["true"], r["profile"], r["crowded"]) for r in members}) == 1
        )
        for r in members:
            assert (
                0
                <= int(r["height_hits"])
                <= int(r["hits"])
                <= min(int(r["true"]), int(r["predicted"]))
            )
    for label in ("True", "False"):
        seeds = {int(r["seed"]) for r in rows if r["curved"] == label}
        assert seeds == set(range(55780, 55804))


def test_dispersion_is_conditional_on_the_same_starting_identities():
    scans = [
        dict(protein="X", start_c="20", hot_c="30", target="endpoint", experiment=n)
        for n in ("fast", "slow", "cycle")
    ]
    pairs = {}
    for shape, amp in experimental.CONDITIONS:
        rows = {}
        for label in ("A", "B", "C"):
            for name, h, n in (("fast", 4, 2), ("slow", 5, 0), ("cycle", 14, -5)):
                missed = (
                    label == "C"
                    and name == "cycle"
                    and (shape, amp) == ("linear", "constant")
                )
                rows["endpoint", name, "30", label] = dict(
                    track="" if missed else "7",
                    predicted_h_hz=h if label == "A" else h * 3,
                    predicted_n_hz=n,
                )
        pairs[f"{shape}-{amp}"] = rows
    out = list(tables.dispersion(scans, pairs))
    assert len(out) == 4
    for r in out:
        assert r["eligible"] == 3 and r["complete"] == 2
        assert r["h_median_mad_hz"] == 2 and r["n_median_mad_hz"] == 2
    assert not list(tables.dispersion(scans[:1], pairs))


@requires(
    *(ROOT / f"{s}-{a}/evaluation/comparisons.csv" for s, a in experimental.CONDITIONS)
)
def test_between_scan_displacements_reproduce_all_dispersion_rows():
    summaries = read_csv(TABLES / "dispersion.csv")
    assert len(summaries) == 12
    scores = read_csv(TABLES / "scans.csv")
    fits = {}
    for shape, height in experimental.CONDITIONS:
        data = read_csv(ROOT / f"{shape}-{height}" / "evaluation/comparisons.csv")
        groups = defaultdict(dict)
        for row in data:
            if row["target"] == "endpoint" and row["predicted_h_hz"]:
                groups[row["experiment"]][row["assignment"]] = [
                    float(row["predicted_h_hz"]),
                    float(row["predicted_n_hz"]),
                ]
        fits[shape, height] = groups
    for row in summaries:
        names = {
            r["experiment"]
            for r in scores
            if r["target"] == "endpoint"
            and all(r[k] == row[k] for k in ("protein", "start_c", "hot_c"))
        }
        assert len(names) == int(row["scans"])
        labels = sorted(
            set.intersection(
                *(set(data[name]) for data in fits.values() for name in names)
            )
        )
        assert len(labels) == int(row["complete"])
        data = fits[row["trajectory"], row["amplitude"]]
        values = np.array([[data[name][label] for name in names] for label in labels])
        errors = abs(values - np.median(values, axis=1, keepdims=True))
        mad = np.median(np.median(errors, axis=1), axis=0)
        np.testing.assert_allclose(
            mad, [float(row[k + "_median_mad_hz"]) for k in ("h", "n")]
        )
