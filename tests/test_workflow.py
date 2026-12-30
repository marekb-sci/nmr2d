"""The four publication steps exchange files, never live models or future labels."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import evaluate
import pair
import predict
import view
from benchmarks.demo import write_example
from nmr_tracks import pairing
from nmr_tracks.artifacts import FORMAT, Scan, digest, read_csv, read_scan, write_csv
from nmr_tracks.scoring import evaluate as score
from nmr_tracks.scoring import metrics


def test_prediction_and_training_launcher_are_independent_of_later_stages():
    code = "import sys, json, predict, train; print(json.dumps(sorted(sys.modules)))"
    loaded = json.loads(subprocess.check_output([sys.executable, "-c", code]))
    assert set(loaded).isdisjoint(
        {
            "nmr_tracks.pairing",
            "nmr_tracks.scoring",
            "nmr_viewer",
            "torch",
            "matplotlib",
        }
    )


def panel(folder):
    text = (folder / "index.html").read_text()
    data = text.split('type="application/json">')[1].split("</script>")[0]
    return json.loads(data)[0]


def example():
    meta = dict(
        format=FORMAT,
        stage="raw",
        experiment="test",
        protein="GB3",
        start_c=25,
        hot_c=30,
        control=False,
        profile="cycle",
        method="temporal_refined",
        trajectory="curved",
        amplitude="variable",
        confidence=0.5,
        h_left=10,
        h_right=6,
        n_min=105,
        n_max=132,
        h_mhz=600,
        n_mhz=60,
        h_step=0.01,
        width=401,
        carriers=None,
        mode="states",
        min_bend_hz=0,
        pairs=5,
        tracks=2,
        hot_increment=2,
        t1_s=[0.0005 + i * 0.001 for i in range(5)],
        measured=[True, False, True, True, True],
        fraction=[0, 0.5, 1, 0.5, 0],
    )
    tracks = [
        dict(
            track=track,
            h=[h, h + 0.05, h + 0.10, h + 0.07, h + 0.01],
            n=[118] * 5,
            height=[1, 2, 3, 4, 5],
            assignment="",
            neural_score=0.98,
            bend_rms_hz=0,
            flags="",
        )
        for track, h in ((4, 8.0), (19, 8.15))
    ]
    return Scan(meta, tracks)


def test_separate_cli_steps_need_no_experimental_data_or_network(tmp_path, monkeypatch):
    folder, raw, named, out, html = [
        tmp_path / d for d in ("input", "raw", "paired", "gt", "view")
    ]
    write_example(folder)
    with monkeypatch.context() as blocked:
        blocked.setattr(
            pairing, "read_list", lambda _: pytest.fail("raw stage read a list")
        )
        predict.main(
            [
                str(folder / "demo.ft1"),
                "--profile",
                "linear",
                "--physics",
                "--out",
                str(raw),
            ]
        )
    assert {p.name for p in raw.iterdir()} == {
        "metadata.json",
        "trajectories.csv",
        "magnitude.npy",
    }
    raw_rows = read_csv(raw / "trajectories.csv")
    assert "assignment" not in raw_rows[0]
    assert len(raw_rows) == 15 * 64
    assert {r["measured"] for r in raw_rows} == {"True", "False"}
    hashes = {p: digest(p) for p in raw.iterdir()}
    (folder / "demo.ft1").rename(folder / "unavailable")
    monkeypatch.setattr(predict, "predict_scan", lambda *_: pytest.fail("fit repeated"))
    pair.main(
        [str(raw), "--start-list", str(folder / "start.list"), "--out", str(named)]
    )
    (folder / "start.list").rename(folder / "unavailable.list")
    named_rows = read_csv(named / "trajectories.csv")
    labels = [r.pop("assignment") for r in named_rows]
    assert named_rows == raw_rows and labels.count("") == 64
    hashes.update({p: digest(p) for p in named.iterdir()})
    monkeypatch.setattr(
        pairing, "assign", lambda *_: pytest.fail("future data used for pairing")
    )
    evaluate.main([str(named), "--gt", str(folder / "hot.list"), "--out", str(out)])
    (summary,) = read_csv(out / "summary.csv")
    assert summary["within"] == summary["eligible"] == "13"
    assert summary["missing_start"] == summary["missing_target"] == "1"
    assert not list(tmp_path.rglob("*.html"))
    view.main(
        [
            str(named),
            "--hot-list",
            str(folder / "hot.list"),
            "--list-at",
            "32",
            str(folder / "middle.list"),
            "--out",
            str(html),
        ]
    )
    data = panel(html)
    assert [r["increment"] for r in data["overlays"]] == [0, 32, 63]
    assert data["meta"]["named"] == 14 and len(data["tracks"]) == 15
    assert all(digest(path) == old for path, old in hashes.items())


def test_no_rematching_and_misses_in_denominator(tmp_path):
    start, target = tmp_path / "start.list", tmp_path / "target.list"
    start.write_text("A 118 8\nB 118 8.15\nC 119 9.2\nD 140 8\nE 116 9\n")
    # Swapping the two target labels would give two perfect hits if rematched.
    target.write_text("A 118 8.25\nB 118 8.10\nC 119 9\nD 120 8\nF 119 7\n")
    paired = pairing.pair(example(), start)
    paired.save(tmp_path / "paired")
    summary, rows = score(read_scan(tmp_path / "paired"), target)
    assert [r["track"] for r in rows[:2]] == [4, 19]
    assert [r["status"] for r in rows] == [
        "outside_tolerance",
        "outside_tolerance",
        "unmatched",
        "outside_window",
        "missing_target",
        "missing_start",
    ]
    assert (
        summary["assigned"] == 2 and summary["eligible"] == 3 and summary["within"] == 0
    )
    assert summary["h_mae_hz"] == pytest.approx(90)
    assert summary["n_pearson_r"] is None
    target.write_text("A 118 8.10\nB 118 8.25\nC 119 9\n")
    assert score(paired, target)[0]["rate"] == pytest.approx(2 / 3)


def test_predict_with_start_list_is_identical_to_separate_pairing(tmp_path, capsys):
    source, raw, paired, direct = [
        tmp_path / d for d in ("input", "raw", "paired", "direct")
    ]
    write_example(source)
    start = source / "start.list"
    # No later annotations are available at prediction time.
    (source / "middle.list").rename(tmp_path / "middle.hidden")
    (source / "hot.list").rename(tmp_path / "hot.hidden")
    args = [str(source / "demo.ft1"), "--profile", "linear", "--physics"]
    predict.main([*args, "--out", str(direct), "--start-list", str(start)])
    output = capsys.readouterr().out
    assert "14 of 14 in-window starting labels" in output and "15 tracks" in output
    predict.main([*args, "--out", str(raw)])
    pair.run(raw, paired, start)
    assert {p.name: digest(p) for p in paired.iterdir()} == {
        p.name: digest(p) for p in direct.iterdir()
    }
    scan = read_scan(direct, "paired")
    assert scan.meta["start_list_sha256"] == digest(start)
    assert scan.meta["matching"] == "start_only"
    assert scan.meta["named"] == 14 and len(scan.tracks) == 15
    assert len(read_csv(direct / "shifts.csv")) == 14
    summary, _ = score(scan, tmp_path / "hot.hidden")
    assert summary["within"] == summary["eligible"] == 13


def test_rank_named_tracks_by_motion_from_fitted_start_in_a_cycle(tmp_path):
    scan = example()
    scan.tracks[0]["h"][1] = 8.3  # largest departure before the turning point
    scan.tracks[1]["n"][2] = 119
    start = tmp_path / "start.list"
    start.write_text("A 118 8.01\nB 118 8.15\nC 121 8.0\n")
    folder = tmp_path / "paired"
    pairing.pair(scan, start).save(folder)
    b, a = read_csv(folder / "shifts.csv")
    assert [b["assignment"], a["assignment"]] == ["B", "A"]
    assert a["hot_increment"] == "2" and a["max_increment"] == "1"
    assert float(a["delta_h_ppm"]) == pytest.approx(0.10)
    assert float(a["shift_hz"]) == pytest.approx(60)
    assert float(a["max_shift_hz"]) == pytest.approx(180)
    assert float(b["delta_n_hz"]) == pytest.approx(60)
    assert float(b["shift_hz"]) == pytest.approx(60 * 2**0.5)
    assert read_csv(folder / "assignments.csv")[-1]["status"] == "unmatched"
    row = read_scan(folder, "paired").index_row()
    assert (row["listed"], row["named"], row["ambiguous"]) == (3, 2, 0)


def test_catalog_prediction_uses_each_initial_list_without_later_references(tmp_path):
    folder = tmp_path / "GB3_VT"
    lists = folder / "listy"
    lists.mkdir(parents=True)
    catalog, out = tmp_path / "catalog.csv", tmp_path / "paired"
    catalog.write_text(
        "protein,directory,profile,start_c,hot_c\n"
        "GB3,first,linear,25,35\nGB3,second,linear,30,35\n"
    )
    for name, temperature in (("first", 25), ("second", 30)):
        scan = folder / name
        data = write_example(scan)
        (scan / "demo.ft1").rename(scan / "test.ft1")
        h, n = data.path[0, 0]
        (lists / f"{temperature}_stable_assigned.list").write_text(f"{name} {n} {h}\n")
    (lists / "35_stable_assigned.list").write_text("deliberately invalid\n")
    args = [
        "--catalog",
        str(catalog),
        "--root",
        str(tmp_path),
        "--out",
        str(out),
        "--physics",
    ]
    with pytest.raises(SystemExit):
        predict.main([*args, "--start-list", str(lists / "25_stable_assigned.list")])
    assert not out.exists()
    predict.main([*args, "--catalog-start-lists"])
    rows = read_csv(out / "scans.csv")
    assert len(rows) == 2
    for row in rows:
        assert row["stage"] == "paired" and row["named"] == "1"
        assert row["listed"] == "1" and row["ambiguous"] == "0"
        scan = read_scan(out / row["experiment"], "paired")
        assert scan.annotations[0]["assignment"] == Path(row["experiment"]).name


def test_cycles_and_explicit_increments(tmp_path):
    scan = example()
    start, target = tmp_path / "start.list", tmp_path / "other.list"
    start.write_text("A 118 8\n")
    paired = pairing.pair(scan, start)
    target.write_text("A 118 8.10\n")
    assert score(paired, target)[0]["within"] == 1
    assert score(paired, target, increment=4)[0]["within"] == 0
    target.write_text("A 118 8.025\n")
    assert score(paired, target, fraction=0.25)[1][0]["err_h"] == pytest.approx(0)
    assert score(paired, target, fraction=0.5)[1][0]["predicted_h"] == pytest.approx(
        8.05
    )
    assert score(paired, target, increment=3)[1][0]["predicted_h"] == pytest.approx(
        8.07
    )
    with pytest.raises(ValueError, match="Increment"):
        score(paired, target, increment=-1)


@pytest.mark.parametrize(
    "flag,index", [("--start-list", 0), ("--hot-list", 2), ("--list-at", 3)]
)
def test_only_one_annotation_needed_for_display(tmp_path, flag, index):
    scan = example()
    raw, out, overlay = tmp_path / "raw", tmp_path / "html", tmp_path / "one.list"
    scan.save(raw)
    marker = scan.positions(index)[1]
    overlay.write_text(f"X</script> 118 {marker[0]}\n")
    args = [flag, str(index)] if flag == "--list-at" else [flag]
    view.main([str(raw), *args, str(overlay), "--out", str(out)])
    data = panel(out)
    assert not data["pixels"]
    assert data["tracks"][1]["assignment"] == "X</script>"
    assert data["tracks"][1]["refs"] == [[index, *marker]]
    assert data["meta"]["anchor"] == index
    assert not read_scan(raw).tracks[1]["assignment"]


def test_empty_lists_and_empty_prediction(tmp_path):
    scan = example()
    scan.tracks = []
    scan.meta["tracks"] = 0
    start, target = tmp_path / "start.list", tmp_path / "target.list"
    start.write_text("A 118 8\n")
    target.write_text("A 118 8.10\n")
    paired = pairing.pair(scan, start)
    paired.save(tmp_path / "paired")
    out = tmp_path / "out"
    evaluate.run(tmp_path / "paired", out, target)
    (summary,) = read_csv(out / "summary.csv")
    assert summary["unmatched"] == "1" and float(summary["rate"]) == 0
    assert summary["h_mae_hz"] == ""
    assert metrics([])["rate"] is None
    view.main([str(tmp_path / "paired"), "--out", str(tmp_path / "view")])
    assert panel(tmp_path / "view")["tracks"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="Optional Node runtime absent")
def test_exported_viewer_controls(tmp_path, gallery_run):
    """Run the actual exported scripts, including a later-only and an empty scan."""
    scan = example()
    scan.meta["profile"] = "provided"
    scan.save(tmp_path / "raw")
    hot = tmp_path / "hot.list"
    hot.write_text("X</script> 118 8.10\n")
    scan.tracks = []
    scan.meta.update(tracks=0, profile="linear", fraction=[0] * 5)
    scan.save(tmp_path / "empty")

    documents = []
    for folder, args in (
        (tmp_path / "raw", ["--hot-list", str(hot)]),
        (tmp_path / "empty", []),
        (
            gallery_run / "paired",
            ["--list-at", "32", str(gallery_run / "input/middle.list")],
        ),
    ):
        out = tmp_path / (folder.name + "-viewer")
        view.main([str(folder), "--out", str(out), *args])
        documents.append(out / "index.html")
    smoke = Path(__file__).with_name("viewer_smoke.js")
    subprocess.run(["node", smoke, *documents], check=True)
    for gallery in ("maps", "shifts"):
        html = (gallery_run / "galleries" / gallery / "index.html").read_text()
        script = html.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=script, text=True, check=True)


def test_invalid_or_mixed_artifacts_fail_early(tmp_path):
    raw = tmp_path / "raw"
    scan = example()
    scan.save(raw)
    with pytest.raises(ValueError, match="paired"):
        score(scan, tmp_path / "no.list")
    with pytest.raises(ValueError, match="separate"):
        pair.run(raw, raw, tmp_path / "no.list")
    path = raw / "trajectories.csv"
    rows = read_csv(path)
    rows[1]["increment"] = "0"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Inconsistent"):
        read_scan(raw)
    write_csv(path, rows[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        read_scan(raw)
    with pytest.raises(ValueError, match="paired"):
        read_scan(raw, "paired")


def test_catalog_modes_never_load_later_lists_during_pairing(tmp_path):
    raw, paired, out = [tmp_path / d for d in ("raw", "paired", "evaluation")]
    lists = tmp_path / "GB3_VT" / "listy"
    lists.mkdir(parents=True)
    (lists / "25_stable_assigned.list").write_text("A 118 8\n")
    rows = []
    for name, hot in [("cycle", 35), ("control", 25)]:
        scan = example()
        source = lists.parent / name / "test.ft1"
        scan.meta.update(
            experiment=f"GB3/{name}", source=str(source), hot_c=hot, control=hot == 25
        )
        if hot == 25:
            scan.meta.update(
                profile="linear", hot_increment=4, fraction=[0, 0.25, 0.5, 0.75, 1]
            )
        scan.save(raw / scan.meta["experiment"])
        rows.append(scan.index_row())
    write_csv(raw / "scans.csv", rows)
    (lists / "35_stable_assigned.list").write_text("invalid data\n")
    pair.run(raw, paired)
    (lists / "35_stable_assigned.list").write_text("A 118 8.10\n")
    (lists / "30_stable_assigned.list").write_text("A 118 8.05\n")
    evaluate.run(paired, out)
    summaries = read_csv(out / "summary.csv")
    assert [row["target"] for row in summaries] == [
        "intermediate",
        "endpoint",
        "control",
    ]
    assert [row["within"] for row in summaries] == ["1", "1", "1"]
    assert all(row["h_pearson_r"] == "" for row in summaries)


def test_single_acquisition_can_use_measured_temperatures(tmp_path):
    folder, raw = tmp_path / "input", tmp_path / "raw"
    example = write_example(folder)
    temperatures = folder / "thermometer.txt"
    temperatures.write_text("".join(f"{25 + 5 * g:.12f}\n" for g in example.fraction))
    args = [
        str(folder / "demo.ft1"),
        "--temperatures",
        str(temperatures),
        "--physics",
        "--out",
        str(raw),
    ]
    with pytest.raises(SystemExit):
        predict.main(args)
    predict.main([*args, "--start", "25", "--hot", "30"])
    scan = read_scan(raw, "raw")
    assert scan.meta["profile"] == "provided"
    assert scan.meta["start_c"] == 25 and scan.meta["hot_c"] == 30
    assert scan.meta["temperatures_sha256"] == digest(temperatures)
    assert scan.meta["fraction"] == pytest.approx(example.fraction)
    assert scan.meta["hot_increment"] == 63
    assert "assignment" not in scan.fields
