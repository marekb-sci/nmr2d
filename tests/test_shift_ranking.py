"""Rank checks include missed reference movers and preserve the exported order."""

import pytest
from test_workflow import example

import evaluate
from benchmarks.shift_ranking import main, ranking, study
from nmr_tracks.artifacts import read_csv
from nmr_tracks.pairing import pair


def test_a_missed_peak_and_a_missing_target_both_affect_the_top_list():
    annotations = [
        dict(assignment=name, track=i, status="paired")
        for i, name in enumerate("ABC", 1)
    ]
    annotations.append(dict(assignment="D", status="unmatched", track=None))
    shifts = [
        dict(assignment=a["assignment"], track=a["track"], shift_hz=h)
        for a, h in zip(annotations[:3], (90, 50, 20), strict=True)
    ]
    references = [
        dict(assignment="A", status="missing_target", track=1),
        dict(
            assignment="B",
            status="within",
            track=2,
            ref_h_start=8,
            ref_n_start=118,
            ref_h=8.08,
            ref_n=118,
            predicted_h_hz=50,
            predicted_n_hz=0,
        ),
        dict(
            assignment="C",
            status="outside_tolerance",
            track=3,
            ref_h_start=8,
            ref_n_start=118,
            ref_h=8.1,
            ref_n=118,
            predicted_h_hz=20,
            predicted_n_hz=0,
        ),
        dict(
            assignment="D",
            status="unmatched",
            track=None,
            ref_h_start=8,
            ref_n_start=118,
            ref_h=8,
            ref_n=120,
        ),
    ]
    stats = ranking(annotations, shifts, references, (600, 60), 2)
    assert stats["compared"] == 2 and stats["eligible"] == 3
    assert stats["spearman_r"] == pytest.approx(-1)
    # A and B lead the predictions. D and C lead the references.
    assert stats["top_overlap"] == 0
    assert stats["top_without_target"] == stats["top_missed_at_start"] == 1
    with pytest.raises(ValueError, match="starting assignments"):
        ranking(annotations, shifts[::-1], references, (600, 60), 2)
    shifts[2]["shift_hz"] = 19
    with pytest.raises(ValueError, match="Different fitted displacement"):
        ranking(annotations, shifts, references, (600, 60), 2)


def test_one_scan_can_be_ranked_from_paired_files_without_raw_data(tmp_path):
    start, hot = tmp_path / "start.list", tmp_path / "hot.list"
    start.write_text("A 118 8\nB 118 8.15\n")
    hot.write_text("A 118 8.1\nB 119 8.25\n")
    scan = example()
    scan.tracks[1]["n"][2] = 119
    paired, scored, out = [tmp_path / d for d in ("paired", "scored", "ranks")]
    pair(scan, start).save(paired)
    evaluate.run(paired, scored, hot)
    main([str(paired), str(scored), "--top", "1", "--out", str(out)])
    (row,) = read_csv(out / "rankings.csv")
    assert row["listed"] == row["named"] == row["compared"] == "2"
    assert row["top_k"] == "1"
    assert row["ambiguous_compared"] == row["ambiguous_within"] == "0"
    assert row["reference_top"] == row["top_overlap"] == "1"
    assert float(row["spearman_r"]) == pytest.approx(1)
    with pytest.raises(ValueError, match="positive"):
        list(study(paired, scored, 0))
