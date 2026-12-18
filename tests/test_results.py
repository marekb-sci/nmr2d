"""Audit measured predictions, assignments and reconstructed period-specific scores."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from benchmarks.experimental import CONDITIONS
from nmr_tracks.artifacts import digest, locations, read_csv, read_scan

ROOT = Path("runs/publication")
TABLES = Path("docs/results")
FITS = [f"{shape}-{amp}" for shape, amp in CONDITIONS]
FITS.extend(("physics-linear-variable", "physics-curved-variable"))


@pytest.fixture(scope="module", params=FITS)
def folder(request):
    path = ROOT / request.param
    if not (path / "evaluation/summary.csv").exists():
        pytest.skip(f"Measured results absent in {path}")
    return path


def test_every_trajectory_sample_and_digest(folder):
    """No filtering, refitting or renumbering can happen during pairing."""
    raw, paired = folder / "raw", folder / "paired"
    inputs = {r["experiment"]: r for r in read_csv(TABLES / "inputs.csv")}
    assert locations(raw) == locations(paired) == list(map(Path, inputs))
    for path in locations(raw):
        before = read_scan(raw / path, "raw")
        after = read_scan(paired / path, "paired")
        m = after.meta
        assert (
            m["source_sha256"]
            == before.meta["source_sha256"]
            == inputs[str(path)]["sha256"]
        )
        assert digest(raw / path / "magnitude.npy") == digest(
            paired / path / "magnitude.npy"
        )
        assert m["measured"] == before.meta["measured"]
        assert m["fraction"] == before.meta["fraction"]
        assert m["t1_s"] == before.meta["t1_s"]
        hot = m["hot_increment"]
        assert m["fraction"][hot] == max(m["fraction"])
        if m["profile"] == "cycle":
            assert 0 < hot < m["pairs"] - 1
        else:
            assert hot == m["pairs"] - 1
        for p, q in zip(before.tracks, after.tracks, strict=True):
            assert p == dict(q, assignment="")
            assert min(q["height"]) >= 0
            if m["amplitude"] == "constant":
                assert np.ptp(q["height"]) == pytest.approx(0, abs=1e-10)
            if m["method"].startswith("physics"):
                assert p["neural_score"] is None
            else:
                assert 0.5 < p["neural_score"] <= 1
            if m["trajectory"] == "linear":
                for axis in ("h", "n"):
                    x = q[axis]
                    chord = x[0] + np.array(m["fraction"]) * (x[hot] - x[0])
                    np.testing.assert_allclose(x, chord, rtol=0, atol=1e-12)


def test_reports_use_frozen_assignments_and_the_first_heating_crossing(folder):
    details = defaultdict(list)
    for row in read_csv(folder / "evaluation/comparisons.csv"):
        details[row["experiment"]].append(row)
    totals = defaultdict(Counter)
    assert len(details) == 40
    for name, rows in details.items():
        scan = read_scan(folder / "paired" / name, "paired")
        tracks = {p["assignment"]: p for p in scan.tracks if p["assignment"]}
        hot = scan.meta["hot_increment"]
        fraction = scan.meta["fraction"][: hot + 1]
        assert np.all(np.diff(fraction) >= 0)
        seen = set()
        for row in rows:
            key = row["assignment"], row["target_c"]
            assert key not in seen
            seen.add(key)
            peak = tracks.get(row["assignment"])
            assert row["track"] == (str(peak["track"]) if peak else "")
            totals[name, row["target_c"]][row["status"]] += 1
            if row["status"] in ("missing_target", "missing_start", "outside_window"):
                assert not row["predicted_h"]
                continue
            if not peak:
                assert row["status"] == "unmatched" and not row["predicted_n"]
                continue
            passed = True
            for axis, tolerance in (("h", 0.020), ("n", 0.150)):
                if row["target"] == "intermediate":
                    x = np.interp(
                        float(row["fraction"]), fraction, peak[axis][: hot + 1]
                    )
                else:
                    x = peak[axis][hot]
                error = x - float(row["ref_" + axis])
                change = x - peak[axis][0]
                assert x == pytest.approx(float(row["predicted_" + axis]), abs=1e-10)
                assert error == pytest.approx(float(row["err_" + axis]), abs=1e-10)
                assert change * scan.meta[axis + "_mhz"] == pytest.approx(
                    float(row[f"predicted_{axis}_hz"]), abs=1e-8
                )
                passed &= abs(error) <= tolerance
            assert passed == (row["status"] == "within")
    for score in read_csv(folder / "evaluation/summary.csv"):
        counts = totals[score["experiment"], score["target_c"]]
        for status, count in counts.items():
            assert int(score[status]) == count
        assert int(score["eligible"]) == sum(
            counts[k] for k in ("within", "outside_tolerance", "unmatched")
        )


def test_viewer_data_and_aggregate(folder):
    path = folder / "viewer/index.html"
    if not path.exists():
        pytest.skip("Optional batch viewer is absent")
    source = path.read_text()
    panels = json.loads(
        source.split('type="application/json">')[1].split("</script>")[0]
    )
    scores = {
        r["experiment"]: r
        for r in read_csv(folder / "evaluation/summary.csv")
        if r["target"] != "intermediate"
    }
    assert len(panels) == len(scores) == 40
    for panel in panels:
        m = panel["meta"]
        row = scores[m["experiment"]]
        assert len(panel["tracks"]) == int(row["tracks"])
        assert len(panel["g"]) == len(panel["t1"]) == int(row["pairs"])
        assert sum(bool(t["assignment"]) for t in panel["tracks"]) == int(row["named"])
        assert m["stage"] == "paired"
        assert panel["pixels"]
        for t in panel["tracks"]:
            for key in ("h", "n", "height"):
                assert len(t[key]) == m["pairs"]
            assert (t["h_start"], t["n_start"]) == (t["h"][0], t["n"][0])
            assert t["h_hot"] == t["h"][m["hot_increment"]]
            assert t["n_hot"] == t["n"][m["hot_increment"]]
        assert panel["overlays"][0]["increment"] == 0
        assert panel["overlays"][-1]["increment"] == m["hot_increment"]
    for row in read_csv(folder / "evaluation/groups.csv"):
        if row["group"] == "all" and row["target"] in ("control", "endpoint"):
            members = [s for s in scores.values() if s["target"] == row["target"]]
            for key in ("tracks", "named", "eligible", "assigned", "within"):
                assert int(row[key]) == sum(int(s[key]) for s in members)
