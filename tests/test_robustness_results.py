"""Cross-check the archived follow-up without access to the experimental FT1s."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pytest

from benchmarks.fidelity import CHECKS
from benchmarks.retraining_figure import changes
from nmr_tracks.artifacts import read_csv

RESULTS = Path("docs/results/improvement")
PRIMARY = "balanced46-d:score30"


def read(split, table):
    return read_csv(RESULTS / split / f"{table}.csv")


@pytest.mark.parametrize("split", ["check", "both", "development"])
def test_frozen_recipes_match_the_scan_and_signal_counts(split):
    methods = [r["method"] for r in read_csv(RESULTS / "frozen.csv")]
    summary = read(split, "summary")
    assert len(set(methods)) == 9
    assert sorted(r["method"] for r in summary) == sorted(methods)
    scans = read(split, "scans")
    coverage = read(split, "coverage")
    signal = read(split, "signal")
    for result in summary:
        method = result["method"]
        records = [r for r in coverage if r["method"] == method]
        names = {r["experiment"] for r in records}
        assert (
            len(records)
            == len(names)
            == {"check": 19, "both": 40, "development": 21}[split]
        )
        for r in records:
            assert (r["split"] == "check") == (r["experiment"] in CHECKS)
            assert int(r["tracks"]) == int(r["named"]) + int(r["unnamed"])
            assert int(r["within"]) <= int(r["assigned"]) <= int(r["named"])
        for target in ("endpoint", "intermediate", "control"):
            subset = [
                r for r in scans if r["after"] == method and r["target"] == target
            ]
            hits = sum(int(r["hits_after"]) for r in subset)
            assert hits == int(result[target])
            if target != "intermediate":
                control = str(target == "control")
                assert hits == sum(
                    int(r["within"]) for r in records if r["control"] == control
                )
        folds = [r for r in signal if r["after"] == method]
        assert {r["experiment"] for r in folds} == names
        values = [float(r["difference_pp"]) for r in folds if r["control"] == "False"]
        assert median(values) == pytest.approx(float(result["signal_gain_pp"]))
        assert sum(v > 0 for v in values) == int(result["won"])


def test_combined_tables_are_disjoint_and_simulations_are_counted_once():
    for table in ("coverage", "scans", "signal", "changes"):

        def rows(split):
            return [tuple(r.values()) for r in read(split, table)]

        assert sorted(rows("both")) == sorted(rows("development") + rows("check"))
    synthetic = read("check", "synthetic")
    assert synthetic == read("both", "synthetic")
    for method in read("both", "summary"):
        cases = [r for r in synthetic if r["after"] == method["method"]]
        assert sum(int(r["scans"]) for r in cases) == 744
        for r in cases:
            hits, true, predicted = (int(r[k]) for k in ("hits", "true", "predicted"))
            assert float(r["f1"]) == pytest.approx(2 * hits / (true + predicted))
            assert 0 <= int(r["height_hits"]) <= hits <= min(true, predicted)


def test_hit_changes_explain_each_scan_including_unmatched_labels():
    counts = Counter()
    for row in read("both", "changes"):
        assert row["change"] in {"gained", "lost"}
        assert (row["experiment"] in CHECKS) == (row["split"] == "check")
        for side in ("before", "after"):
            status = row["status_" + side]
            hit_side = "after" if row["change"] == "gained" else "before"
            assert (status == "within") == (side == hit_side)
            if status == "unmatched":
                assert not any(
                    row[k + side] for k in ("track_", "ambiguous_", "err_h_", "err_n_")
                )
            else:
                assert int(row["track_" + side]) > 0
                assert row["ambiguous_" + side] in ("True", "False")
                h, n = float(row["err_h_" + side]), float(row["err_n_" + side])
                assert (abs(h) <= 0.020 and abs(n) <= 0.150) == (status == "within")
        counts[row["after"], row["target"], row["experiment"], row["change"]] += 1
    for row in read("both", "scans"):
        for kind in ("gained", "lost"):
            key = row["after"], row["target"], row["experiment"], kind
            assert counts.pop(key, 0) == int(row[kind])
    assert not counts


def test_plot_preserves_missing_intermediate_lists_and_reserved_scans():
    import numpy as np

    rows = list(changes(RESULTS / "both", follow_up=True))
    assert len(rows) == 24
    assert sum(label.endswith("•") for label, _ in rows) == 11
    values = np.array([points for _, points in rows])
    assert np.isnan(values[:, 1]).sum() == 10
    assert np.nansum(values[:, :2], axis=0).tolist() == [15, 20]
    assert np.all(values[:, -1] > 0)


@pytest.mark.parametrize(
    ("package", "method"),
    [
        ("portable", PRIMARY),
        ("portable-fit", "previous46-h:score30"),
        ("portable-original", "previous"),
        ("portable-average", "balance-d"),
    ],
)
def test_packaged_tracks_match_the_retained_ids_and_catalog_lengths(package, method):
    coverage = {
        r["experiment"]: int(r["tracks"])
        for r in read("both", "coverage")
        if r["method"] == method
    }
    lengths = {
        r["experiment"]: int(r["pairs"])
        for r in read_csv(RESULTS.parent / "inputs.csv")
    }
    replay = read(package, "portable")
    assert len(replay) == len(lengths) == 40
    for r in replay:
        name = r["experiment"]
        assert r["profile"] == r["automatic"]
        assert int(r["positions"]) == coverage.pop(name) * lengths[name]
        assert all(float(v) == 0 for k, v in r.items() if k.startswith("max_abs_"))
    assert not coverage


@pytest.mark.parametrize("table", ["stepped-controls", "gain-recovery"])
def test_gb1_reference_still_matches_the_archived_baseline(table):
    rows = read("gb1", table)
    source = read_csv(RESULTS.parent / f"{table}.csv")
    old = [
        r
        for r in source
        if r["trajectory"] == "curved" and r["amplitude"] == "variable"
    ]
    new = [r for r in rows if r["method"] == "previous"]
    for a, b in zip(old, new, strict=True):
        for k, v in a.items():
            if k.startswith("median_"):
                assert float(v) == pytest.approx(float(b[k]))
            else:
                assert v == b[k]


def test_offline_comparison_is_generated_from_all_frozen_rows():
    from benchmarks.robustness import explore

    page = (RESULTS / "comparison.html").read_text(encoding="utf-8")
    assert explore.build(RESULTS) == page
    assert "http:" not in page and "https:" not in page
    data = explore.measured(RESULTS / "check")
    assert data["endpoint"]["All applicable scans"][PRIMARY] == [702, 663, 666, 3]
    assert data["intermediate"]["All applicable scans"][PRIMARY] == [835, 791, 791, 0]
    for metric, groups in data.items():
        for methods in groups.values():
            assert set(methods) == set(explore.LABELS)
            if metric not in ("q", "stable"):
                for _, a, b, delta in methods.values():
                    assert b - a == pytest.approx(delta)


@pytest.mark.parametrize(
    ("arm", "baseline"),
    [("detector-check", "previous46-h:score30"), ("inference-check", "balance-d")],
)
def test_direct_synthetic_comparisons_start_from_the_correct_fit(arm, baseline):
    panels = read("check", "synthetic") + read("conditioned", "synthetic")
    scores = {
        (r["after"], r["condition"]): r
        for r in panels
        if r["after"] in (baseline, PRIMARY)
    }
    records = [r for r in read(arm, "sensitivity") if r["condition"] != "measured"]
    assert len(records) == 10 * 3
    for r in records:
        assert r["before"] == baseline and r["after"] == PRIMARY
        condition = r["condition"]
        metric = r["metric"].removesuffix("_gain_pp")
        a = float(scores[baseline, condition][metric])
        b = float(scores[PRIMARY, condition][metric])
        assert float(r["estimate"]) == pytest.approx(100 * (b - a))
        assert int(r["samples"]) == 10_000


def test_raw_scores_are_paired_and_energy_weighted_across_five_folds():
    rows = read("raw-both", "folds")
    methods = {r["method"] for r in read_csv(RESULTS / "frozen.csv")}
    assert len(rows) == len(methods) * 40 * 2 * 5
    groups = defaultdict(list)
    targets = {}
    for r in rows:
        key = r["experiment"], r["pattern"], r["fold"]
        mask = tuple(
            r[k]
            for k in (
                "first",
                "last",
                "withheld",
                "energy",
                "noise_ratio",
                "mode",
                "schedule",
                "fallback",
            )
        )
        assert targets.setdefault(key, mask) == mask
        assert r["mode"] == r["original_mode"]
        assert float(r["error"]) >= 0 and float(r["energy"]) > 0
        groups[r["method"], r["pattern"], r["experiment"]].append(r)
    assert len(targets) == 40 * 2 * 5
    all_scans = read("raw-both", "scans")
    for record in all_scans:
        group = groups.pop((record["after"], record["pattern"], record["experiment"]))
        assert sorted(int(r["fold"]) for r in group) == [1, 2, 3, 4, 5]
        energy = sum(float(r["energy"]) for r in group)
        q = 1 - sum(float(r["error"]) for r in group) / energy
        assert q == pytest.approx(float(record["current"]))
    assert not groups
    assert [r for r in all_scans if r["experiment"] in CHECKS] == read(
        "raw-check", "scans"
    )


@pytest.mark.parametrize("split", ["raw-check", "raw-both"])
def test_block_summary_pools_the_same_scans_as_the_five_fold_total(split):
    totals = {
        (r["after"], r["control"]): r
        for r in read(split, "summary")
        if r["pattern"] == "block"
    }
    for r in read(split, "blocks"):
        assert float(r["p025_gain_pp"]) <= float(r["p975_gain_pp"])
        if r["section"] != "all":
            continue
        total = totals.pop((r["after"], r["control"]))
        for key in ("median_gain_pp", "previous_pct", "current_pct", "wins", "scans"):
            assert float(r[key]) == pytest.approx(float(total[key]))
    assert not totals


def test_conditioned_study_preserves_the_protocol_and_population_counts():
    synthetic = read("conditioned", "synthetic")
    for method in read_csv(RESULTS / "frozen.csv"):
        panel = [r for r in synthetic if r["after"] == method["method"]]
        assert len(panel) == 3
        assert {r["condition"] for r in panel} == {"free", "list", "list-ft1"}
        for r in panel:
            assert r["study"] == "anchored"
            assert int(r["scans"]) == 3 * 24 and int(r["true"]) == 7749
            assert float(r["f1"]) == pytest.approx(
                2 * int(r["hits"]) / (int(r["true"]) + int(r["predicted"]))
            )


@pytest.mark.parametrize("split", ["check", "both"])
@pytest.mark.parametrize(
    ("intervention", "baseline"),
    [("detector", "previous46-h:score30"), ("inference", "balance-d")],
)
def test_raw_component_effects_use_the_same_folds(split, intervention, baseline):
    scores = {
        (r["after"], r["pattern"], r["experiment"]): float(r["current"])
        for r in read(f"raw-{split}", "scans")
    }
    paired = read(f"raw-{intervention}-{split}", "scans")
    assert len(paired) == 2 * (19 if split == "check" else 40)
    for r in paired:
        assert r["before"] == baseline and r["after"] == PRIMARY
        key = r["pattern"], r["experiment"]
        a, b = scores[baseline, *key], scores[PRIMARY, *key]
        assert a == float(r["previous"]) and b == float(r["current"])
        assert float(r["difference_pp"]) == pytest.approx((b - a) * 100)


def test_frozen_recipes_match_the_checkpoints_and_completed_tasks():
    import shlex

    jobs = read("recipes", "training")
    assert len(jobs) == 34
    weights = {r["path"]: r["sha256"] for r in read("recipes", "averages")}
    for job in jobs:
        args = shlex.split(job["arguments"])
        folder = Path(args[args.index("--out") + 1])
        file = "detector.npz" if job["network"] == "detector" else "trajectory.npz"
        weights[str(folder / file)] = job["checkpoint_sha256"]
        assert 0 < int(job["selected_step"]) <= int(job["steps"])
    methods = {r["name"]: r for r in read("recipes", "methods")}
    frozen = read_csv(RESULTS / "frozen.csv")
    original = next(r for r in frozen if r["method"] == "previous")
    for row in frozen:
        name, _, cutoff = row["method"].partition(":")
        if cutoff:
            assert float(cutoff.removeprefix("score")) / 100 == float(
                row["final_above"]
            )
        else:
            assert float(row["final_above"]) == 0.5
        args = shlex.split(methods[name]["arguments"])
        for net in ("detector", "temporal"):
            path = row[net]
            assert args[args.index("--" + net) + 1] == path
            digest = (
                original[net + "_sha256"] if path == original[net] else weights[path]
            )
            assert digest == row[net + "_sha256"]
        tasks = set(methods[name]["tasks"].split())
        for split in ("development", "check"):
            assert {f"{split}/observed", f"{split}/hidden"} <= tasks
            assert {f"raw/{split}/interleaved", f"raw/{split}/block"} <= tasks
        assert {"confirm", "voigt", "anchored"} <= tasks


def test_timed_replays_reverse_order_and_preserve_unfiltered_outputs():
    from benchmarks.robustness.runtime import METHODS

    def indexed(directory):
        rows = read(directory, "runtime")
        positions = Counter((r["method"], int(r["order"])) for r in rows)
        assert len(rows) == 40 * len(METHODS)
        assert all(
            positions[method, i] == 10 for method in METHODS for i in range(1, 5)
        )
        return {(r["experiment"], r["method"]): r for r in rows}

    a = indexed("runtime")
    b = indexed("runtime-reverse")
    assert a.keys() == b.keys() and len(a) == 160
    for key, first in a.items():
        second = b[key]
        assert int(first["order"]) + int(second["order"]) == 5
        assert first["output_sha256"] == second["output_sha256"]
        assert first["pairs"] == second["pairs"]
        assert 0 < float(first["cpu_seconds"]) and 0 < float(second["cpu_seconds"])
