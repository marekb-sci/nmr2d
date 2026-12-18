"""Reproduce the published comparisons from small, redistributable tables."""

import json
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from benchmarks import holdout, synthetic, tables
from benchmarks.experimental import CONDITIONS
from benchmarks.trajectories import simulate
from nmr_tracks.artifacts import read_csv

RESULTS = Path("docs/results")


def test_synthetic_comparison_preserves_layout_mean_strength_and_missingness():
    args = dict(profile="cycle", n=64, seed=55780, missing=True, crowded=True)
    constant = simulate(**args, amplitude="constant")
    variable = simulate(**args, amplitude="variable")
    assert len(list(synthetic.conditions())) == 384
    np.testing.assert_array_equal(constant.path, variable.path)
    np.testing.assert_array_equal(constant.fraction, variable.fraction)
    np.testing.assert_allclose(constant.height.mean(1), variable.height.mean(1))
    np.testing.assert_array_equal(np.ptp(constant.height, axis=1), 0)
    assert np.all(np.ptp(variable.height, axis=1) > 0)
    assert np.array_equal(
        constant.spectrum.signal.any(axis=1), variable.spectrum.signal.any(axis=1)
    )
    linear = simulate(**args, curved=False, amplitude="variable")
    np.testing.assert_array_equal(linear.height, variable.height)
    assert not np.allclose(linear.path, variable.path)


def test_partial_matrix_checks_settings_and_every_input(tmp_path):
    weights = tmp_path / "weights"
    weights.write_bytes(b"fixture")
    args = Namespace(
        out=tmp_path / "work",
        weights=weights,
        trajectory_weights=weights,
        confidence=0.5,
        resume=False,
    )
    cases = list(synthetic.conditions())[:2]
    assert synthetic.previous_results(args, cases) == []
    rows = [
        dict(**cases[0], fit=model, fit_amplitude=amp, confidence=0.5)
        for model in synthetic.FITS
        for amp in synthetic.AMPLITUDES
    ]
    args.resume = True
    synthetic.checkpoint(args.out, rows)
    assert len(synthetic.previous_results(args, cases)) == 6
    synthetic.checkpoint(args.out, rows[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        synthetic.previous_results(args, cases)
    rows[0]["seed"] = -1
    synthetic.checkpoint(args.out, rows)
    with pytest.raises(ValueError, match="Unexpected checkpoint row"):
        synthetic.previous_results(args, cases)
    weights.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="settings or weights changed"):
        synthetic.previous_results(args, cases)


def test_holdout_refits_cannot_see_hidden_signal(monkeypatch):
    example = simulate("linear", 64, 55780, missing=True)
    scan = example.spectrum
    original = scan.signal.copy()
    seen = []
    observed = original.any(axis=1)

    def fake_fit(masked, profile):
        assert profile == "linear"
        keep = masked.signal.any(axis=1)
        np.testing.assert_equal(masked.signal[keep], original[keep])
        assert not masked.signal[~observed].any()
        seen.append(observed & ~keep)
        return masked

    monkeypatch.setattr(holdout, "estimate", fake_fit)
    monkeypatch.setattr(holdout, "select_tracks", lambda fit, cutoff: [])
    monkeypatch.setattr(holdout, "fitted_signal", lambda fit, tracks: fit.signal)
    folds = list(holdout.holdout(scan, "linear", {}))
    np.testing.assert_equal(np.sum(seen, axis=0), observed.astype(int))
    np.testing.assert_equal(scan.signal, original)
    assert len(folds) == 5
    assert sum(r["withheld"] for r in folds) == observed.sum()
    assert sum(r["energy"] for r in folds) == pytest.approx((abs(original) ** 2).sum())
    assert all(r["energy"] == r["error"] > 0 for r in folds)


def test_measured_table_consistency():
    rows = read_csv(RESULTS / "scans.csv")
    groups = read_csv(RESULTS / "groups.csv")
    sources = read_csv(RESULTS / "inputs.csv")
    assert len(sources) == len({s["experiment"] for s in sources}) == 40
    assert len({s["sha256"] for s in sources}) == 40
    for network in ("detector", "temporal"):
        assert len({s[network] for s in sources}) == 1
        assert len(sources[0][network]) == 64
    lists = {}
    totals = {}
    for shape, amp in CONDITIONS:
        selected = [
            r for r in rows if r["trajectory"] == shape and r["amplitude"] == amp
        ]
        assert Counter(r["target"] for r in selected) == {
            "endpoint": 24,
            "control": 16,
            "intermediate": 30,
        }
        for r in selected:
            key = r["experiment"], r["target"], r["target_c"]
            digests = r["start_sha256"], r["gt_sha256"]
            assert lists.setdefault(key, digests) == digests
            assert int(r["eligible"]) == int(r["unmatched"]) + int(r["assigned"])
            assert int(r["assigned"]) == int(r["within"]) + int(r["outside_tolerance"])
        for g in groups:
            if (g["trajectory"], g["amplitude"]) != (shape, amp):
                continue
            members = [
                r
                for r in selected
                if r["target"] == g["target"]
                and g["group"] in ("all", r["protein"], r["profile"])
            ]
            if g["group"] == "all":
                totals[g["target"], f"{shape}-{amp}"] = int(g["within"])
            assert len(members) == int(g["lists"])
            assert len({r["experiment"] for r in members}) == int(g["scans"])
            for field in ("within", "eligible", "unmatched", "ambiguous", "assigned"):
                assert sum(int(r[field]) for r in members) == int(g[field])
            assert float(g["rate"]) == pytest.approx(
                int(g["within"]) / int(g["eligible"])
            )
    assert len(lists) == 70
    contrasts = read_csv(RESULTS / "contrasts.csv")
    assert len(contrasts) == 9
    for r in contrasts:
        same = int(r["both"]) + int(r["neither"])
        assert same + int(r["first_only"]) + int(r["second_only"]) == int(r["eligible"])
        for side in ("first", "second"):
            assert (
                int(r["both"]) + int(r[f"{side}_only"]) == totals[r["target"], r[side]]
            )


def test_synthetic_table_consistency():
    rows = read_csv(RESULTS / "synthetic-scans.csv")
    tables.check_matrix(rows)
    expected = list(synthetic.summarize(rows))
    results = read_csv(RESULTS / "synthetic.csv")
    assert len(results) == 24
    for summary, saved in zip(expected, results, strict=True):
        assert summary["scans"] == 96
        assert summary["true"] == 3120
        assert {k: str(v) for k, v in summary.items()} == saved
    # Totals alone would miss duplicated and omitted layouts.
    rows[0] = rows[6]
    with pytest.raises(ValueError, match="Unexpected synthetic condition"):
        tables.check_matrix(rows)


def test_release_notebooks_have_executed_outputs_and_valid_code():
    paths = sorted(Path("notebooks").glob("0*.ipynb"))
    assert len(paths) >= 4
    for path in paths:
        notebook = json.loads(path.read_text())
        assert notebook["nbformat"] == 4
        seen = set()
        plots = 0
        for cell in notebook["cells"]:
            assert cell["id"] not in seen
            seen.add(cell["id"])
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
                assert cell["execution_count"] is not None
                for output in cell["outputs"]:
                    assert output["output_type"] != "error"
                    plots += "image/png" in output.get("data", {})
        assert plots > 0


def test_all_fold_errors_reproduce_the_reported_signal_scores():
    rows = read_csv(RESULTS / "signal-folds.csv")
    scores = read_csv(RESULTS / "signal.csv")
    sources = {r["experiment"]: r for r in read_csv(RESULTS / "inputs.csv")}
    assert len(rows) == 800 and len(scores) == 160
    masks = {}
    for scan in scores:
        name = scan["experiment"]
        selected = [
            r
            for r in rows
            if all(r[k] == scan[k] for k in ("experiment", "trajectory", "amplitude"))
        ]
        assert [int(r["fold"]) for r in selected] == [1, 2, 3, 4, 5]
        for r in selected:
            target = r["energy"], r["withheld"]
            assert masks.setdefault((name, r["fold"]), target) == target
        assert sum(int(r["withheld"]) for r in selected) == int(scan["observed"])
        assert int(scan["observed"]) == int(sources[name]["pairs"])
        error = sum(float(r["error"]) for r in selected)
        energy = sum(float(r["energy"]) for r in selected)
        assert energy == pytest.approx(float(scan["energy"]))
        assert error == pytest.approx(float(scan["error"]))
        assert (1 - error / energy) == pytest.approx(float(scan["explained"]))
    assert len(masks) == 200


def test_report_builds_from_public_tables(tmp_path):
    from benchmarks.report import build

    pdf = tmp_path / "main-results.pdf"
    build(RESULTS, pdf)
    content = pdf.read_bytes()
    assert content.startswith(b"%PDF-")
    assert b"/Count 6" in content
    assert b"Tracking peaks as a sample heats" in content
    assert content.rstrip().endswith(b"%%EOF")
