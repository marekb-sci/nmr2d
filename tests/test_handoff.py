"""One-file CPU inference on detached NMRPipe acquisitions."""

import csv
import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from local_data import networks
from PIL import Image
from test_trajectories import single_peak

from benchmarks.demo import write_example
from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import read_csv
from nmr_tracks.experiments import GB1_ROOT, Experiment, is_calibrated_gb1
from nmr_tracks.pairing import read_list
from nmr_tracks.prediction import bend_rms
from nmr_tracks.reconstruct import frame_indices, requested_frames, write_sparky
from nmr_viewer import handoff
from nmr_viewer.bundle import build
from nmr_viewer.predict_batch import combine, new_handoff, package, run_scan


def write_scan(path, mode="states", bend=-1):
    """Encode the curved test peak as an FT1 with no acquisition sidecars."""
    s, truth, height, _ = single_peak(bend, gaps=True)
    signal = s.signal.copy()
    n, width = signal.shape
    if mode == "states":
        signal[::2] *= -1
    else:
        # Remove the half dwell of the simulated States-TPPI scan.
        signal *= np.exp(-1j * np.pi * (truth[:, 1] - s.n_carrier) / 35)[:, None]
        if mode == "echo":
            signal *= -1j
    head = np.zeros(512)
    head[[2, 9, 56, 66, 67, 99, 100, 101, 119, 218, 219, 220, 229]] = [
        2.345,
        2,
        1,
        4.77,
        s.n_carrier,
        width,
        600 * s.h_step * width,
        600 * s.proton(width - 1),
        600,
        60,
        n,
        1,
        s.n_sw,
    ]
    rows = np.empty((n * 2, width))
    rows[::2], rows[1::2] = signal.real, signal.imag
    np.r_[head, rows.ravel()].astype(">f4").tofile(path)
    return truth, height


def load_output(folder):
    with (folder / "trajectories.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    html = (folder / "index.html").read_text()
    data = html.split('type="application/json">')[1].split("</script>")[0]
    return rows, json.loads(data)[0]


def check_png(path):
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.width >= 1600 and image.height >= 900
        image.verify()


def check_guide(root, scan):
    """Keep the delivered guide in sync with actual file names and column order."""
    guide = Path("docs/handoff.md").read_text(encoding="utf-8")
    for folder in (root, scan):
        assert (folder / "README.md").read_text(encoding="utf-8") == guide
        for path in folder.iterdir():
            if path.is_file():
                assert f"`{path.name}`" in guide
    for path in [*root.glob("*.csv"), *scan.glob("*.csv")]:
        section = guide.split(f"### `{path.name}`\n", 1)[1].split("\n#", 1)[0]
        columns = re.findall(r"^\| `(\w+)` \| \S", section, re.MULTILINE)
        with path.open(encoding="utf-8") as stream:
            assert next(csv.reader(stream)) == columns, (
                f"Update docs/handoff.md for {path.name}"
            )
    with gzip.open(root / "trajectories.csv.gz", "rt") as combined:
        with (scan / "trajectories.csv").open() as local:
            assert next(csv.reader(combined)) == [
                "experiment",
                *next(csv.reader(local)),
            ]
    assert "`keypoints/tNNN.ft2`" in guide and "`keypoints/tNNN.list`" in guide


def read_plane(path):
    """Decode a real untransposed NMRPipe plane independently of its writer."""
    data = np.fromfile(path, dtype="<f4")
    head = data[:512]
    assert head[2] == pytest.approx(2.345)
    assert head[9] == 2 and list(head[24:28]) == [2, 1, 3, 4]
    assert head[55] == head[56] == head[106] == head[220] == head[222] == 1
    assert head[221] == 0
    assert head[16:20].tobytes().split(b"\0")[0] == b"1H"
    assert head[18:20].tobytes().rstrip(b"\0") == b"15N"
    rows, cols = int(head[219]), int(head[99])
    assert rows == head[443] == head[98]
    plane = data[512:].reshape(rows, cols)
    assert head[247] == head[251] == plane.max()
    assert head[248] == head[252] == plane.min()
    h = (head[101] + np.arange(cols - 1, -1, -1) * head[100] / cols) / head[119]
    n = (head[249] + np.arange(rows - 1, -1, -1) * head[229] / rows) / head[218]
    return h, n, plane


@pytest.mark.parametrize("mode", ["states", "echo", "rance-kay"])
def test_mode_from_ft1_alone(tmp_path, mode):
    path = tmp_path / "random_name.ft1"
    write_scan(path, mode)
    assert not is_calibrated_gb1(path)
    s = read_ft1(path, mode="auto")
    expected = read_ft1(path, mode=mode)
    assert s.mode == mode
    np.testing.assert_array_equal(s.signal, expected.signal)
    np.testing.assert_array_equal(s.t1, expected.t1)


def test_bend_depends_on_geometry_in_hz_not_speed():
    t = np.linspace(0, 1, 64)
    line = np.column_stack((6 * t**3, 10 * t**3))
    angle = t * 2 * np.pi * 63 / 64
    ellipse = np.column_stack((6 * np.cos(angle), 2 * np.sin(angle)))
    mhz = np.array([600, 60])
    paths = np.array([line, ellipse]) / mhz + [8, 118]
    straight, curved = bend_rms(paths, mhz)
    assert straight < 1e-10
    assert curved == pytest.approx(np.sqrt(2))


def test_portable_names_are_independent_of_missing_and_wrong_targets(
    tmp_path, monkeypatch
):
    """Run the plotting and export stack without needing neural weights."""
    data = tmp_path / "input"
    write_example(data)
    ft1, start = data / "demo.ft1", data / "start.list"
    monkeypatch.setattr(
        handoff, "predict", lambda s, profile: estimate(s, "linear", flexible=True)
    )
    folder = tmp_path / "output"
    args = [str(ft1), "--out", str(folder)]
    handoff.main([*args, "--start-list", str(start)])
    rows, panel = load_output(folder)
    meta = panel["meta"]
    assert meta["matching"] == "start_only"
    assert meta["named"] == meta["listed"] == 14
    assert meta["matched"] == meta["eligible"] == 0
    assert not meta["has_target"]
    assert meta["h_mae_hz"] is None
    assert len(panel["tracks"]) == 15
    assert sum(len(t["refs"]) for t in panel["tracks"]) == 14
    assert not (folder / "shifts.png").exists()
    assert not (folder / "references.csv").exists()
    check_png(folder / "keypoints.png")
    if shutil.which("node"):
        smoke = Path(__file__).with_name("viewer_smoke.js")
        subprocess.run(["node", smoke, folder / "index.html"], check=True)
    named = {
        file: (folder / file).read_bytes() for file in ("assignments.csv", "shifts.csv")
    }
    target = data / "hot.list"
    # Give S1 the position of a different peak. Hide S2 and put S3 out of band.
    h, n = read_list(target)["S2N-H"]
    target.write_text(f"S1N-H {n} {h}\nS3N-H 250 8\nExtra 118 8\n")
    handoff.main([*args, "--start-list", str(start), "--hot-list", str(target)])
    compared, panel = load_output(folder)
    assert compared == rows
    assert panel["meta"]["named"] == 14
    assert panel["meta"]["matched"] == panel["meta"]["eligible"] == 1
    refs = {r["assignment"]: r for r in read_csv(folder / "references.csv")}
    assert refs["S1N-H"]["status"] == "matched"
    assert float(refs["S1N-H"]["rms_pixels"]) > 4
    assert refs["S2N-H"]["status"] == "missing_target" and refs["S2N-H"]["track"]
    assert refs["S3N-H"]["status"] == "outside_window" and refs["S3N-H"]["track"]
    assert refs["Extra"]["status"] == "missing_start" and not refs["Extra"]["track"]
    assert all((folder / f).read_bytes() == value for f, value in named.items())
    # A rerun with just the positional start list retires stale comparison files.
    handoff.main([str(ft1), str(start), "--out", str(folder)])
    assert (
        not (folder / "shifts.png").exists()
        and not (folder / "references.csv").exists()
    )
    assert load_output(folder)[0] == rows
    assert all((folder / f).read_bytes() == value for f, value in named.items())
    handoff.main(args)
    assert all(not (folder / f).exists() for f in named)


@networks
def test_both_lists_only_name_the_fitted_curves(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "acquisition.ft1"
    truth, height = write_scan(path)
    handoff.main([str(path)])
    rows, panel = load_output(tmp_path / "acquisition_trajectories")
    assert len(rows) == len(truth)
    assert panel["meta"]["method"] == "temporal_refined"
    assert panel["meta"]["confidence"] == 0.5
    assert not panel["meta"]["lists"]
    assert all(not r["assignment"] and float(r["neural_score"]) > 0.5 for r in rows)
    assert [int(r["increment"]) for r in rows if r["measured"] == "False"] == list(
        range(19, 24)
    )
    path_ppm = np.array([[r["h_ppm"], r["n_ppm"]] for r in rows], dtype=float)
    np.testing.assert_allclose(path_ppm[:, 0], truth[:, 0], atol=0.003)
    np.testing.assert_allclose(path_ppm[:, 1], truth[:, 1], atol=0.035)
    assert float(rows[32]["height_noise_units"]) < 0.4 * height[0]
    assert float(rows[-1]["height_noise_units"]) > 0.8 * height[-1]
    assert float(rows[0]["bend_rms_hz"]) > 1

    start, hot = tmp_path / "start.list", tmp_path / "hot.list"
    start.write_text("Assignment w1 w2\nX5N-H 118 8.36658\nY6N-H 116 8.2\n")
    hot.write_text("X5N-H 118.12 8.46042\nZ2N-H 116 8.4\n")
    folder = tmp_path / "named"
    handoff.main([str(path), str(start), str(hot), "--out", str(folder)])
    named, panel = load_output(folder)
    check_png(folder / "keypoints.png")
    check_png(folder / "shifts.png")
    refs = read_csv(folder / "references.csv")
    assert [r["status"] for r in refs] == ["matched", "missing_target", "missing_start"]
    assert refs[0]["track"] == named[0]["track"]
    assert float(refs[0]["gt_n_hz"]) == pytest.approx(0.12 * 60)
    assert float(refs[0]["predicted_h_hz"]) == pytest.approx(
        600 * (float(rows[-1]["h_ppm"]) - float(rows[0]["h_ppm"]))
    )
    assert panel["meta"]["n_pearson_r"] is None
    assert panel["meta"]["eligible"] == panel["meta"]["named"] == 1
    assert panel["tracks"][0]["refs"] == [
        [0, 8.36658, 118],
        [panel["meta"]["hot_increment"], 8.46042, 118.12],
    ]
    assert named == [dict(row, assignment="X5N-H") for row in rows]
    handoff.main([str(path), "--out", str(folder)])
    assert not (folder / "shifts.png").exists()
    assert not (folder / "references.csv").exists()
    assert load_output(folder)[0] == rows


@networks
def test_existing_user_files_survive_a_prediction_without_lists(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "input.ft1"
    write_scan(path)
    for name in ("README.md", "references.csv", "shifts.png"):
        (tmp_path / name).write_bytes(b"unrelated file")
    with pytest.warns(UserWarning, match="left untouched"):
        handoff.main([str(path), "--out", str(tmp_path)])
    for name in ("README.md", "references.csv", "shifts.png"):
        assert (tmp_path / name).read_bytes() == b"unrelated file"
    _, panel = load_output(tmp_path)
    assert panel["meta"]["guide"] == "HSQC-README.md"
    assert (tmp_path / "HSQC-README.md").read_bytes() == Path(
        "docs/handoff.md"
    ).read_bytes()


@networks
def test_unassigned_peak_keeps_every_increment_and_sparky_position(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "pair.ft1"
    truth, _ = write_scan(path)
    data = np.fromfile(path, dtype=">f4")
    signal = data[512:].reshape(-1, int(data[99]))
    signal += np.roll(signal, -38, axis=1) * 0.81
    data.tofile(path)
    start, hot = tmp_path / "start.list", tmp_path / "hot.list"
    for file, (h, n) in zip([start, hot], truth[[0, -1]], strict=True):
        file.write_text(f"K6N-H {n} {h}\nA9N-H 126 8.15\nC5N-H 250 8.3\n")
    handoff.main([str(path), str(start), str(hot), "--frames", "0"])
    folder = tmp_path / "pair_reconstructed"
    rows, panel = load_output(folder)
    assert panel["meta"]["named"] == 1
    assert panel["meta"]["tracks"] == 2
    assert [r["status"] for r in read_csv(folder / "references.csv")] == [
        "matched",
        "unmatched",
        "outside_window",
    ]
    for label in ["K6N-H", ""]:
        samples = [r for r in rows if r["assignment"] == label]
        assert [int(r["increment"]) for r in samples] == list(range(len(truth)))
        for row in samples:
            j = int(row["increment"])
            lines = (folder / f"keypoints/t{j:03d}.list").read_text().splitlines()[2:]
            (line,) = [line for line in lines if line.endswith("track=" + row["track"])]
            assert line.split()[0] == (label or "?-?")
            assert float(line.split()[1]) == pytest.approx(
                float(row["n_ppm"]), abs=5.1e-9
            )
            assert float(line.split()[2]) == pytest.approx(
                float(row["h_ppm"]), abs=5.1e-9
            )


@networks
def test_confidence_and_bend_are_post_fit_filters(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "single.ft1"
    write_scan(path)
    result = handoff.predict(read_ft1(path, mode="auto"))
    tracks, _ = handoff.select(result, 0.5, 0, {}, {})
    (track,) = tracks
    assert not handoff.select(result, track["neural_score"], 0, {}, {})[0]
    assert not handoff.select(result, 0.5, track["bend_rms_hz"] + 0.01, {}, {})[0]
    assert handoff.select(result, 0.5, track["bend_rms_hz"], {}, {})[0] == tracks
    handoff.main([str(path), "--min-bend-hz", "100", "--frames", "0"])
    folder = tmp_path / "single_reconstructed"
    rows, panel = load_output(folder)
    assert not rows and not panel["tracks"]
    assert panel["meta"]["tracks"] == 0
    assert panel["meta"]["ft2_r"] is None
    assert panel["meta"]["fitted_energy"] == 0
    assert not read_plane(folder / "reconstructed.ft2")[2].any()
    assert not read_plane(folder / "keypoints/t000.ft2")[2].any()
    assert not read_list(folder / "keypoints/t000.list")


def test_portable_predictor_uses_selected_checkpoints(tmp_path):
    from nmr_viewer.bundle import main

    detector = tmp_path / "custom.npz"
    temporal = tmp_path / "temporal.npz"
    detector.write_bytes(b"selected detector")
    temporal.write_bytes(b"selected temporal")
    app = tmp_path / "custom.pyz"
    flags = ["--weights", str(detector), "--trajectory-weights", str(temporal)]
    main([*flags, "--out", str(app)])
    with ZipFile(app) as bundle:
        assert bundle.read("nmr_learning/detector.npz") == detector.read_bytes()
        assert bundle.read("nmr_learning/trajectory.npz") == temporal.read_bytes()
        assert "nmr_viewer/fit.json" not in bundle.namelist()
    before = app.read_bytes()
    with pytest.raises(FileNotFoundError):
        build(app, weights=tmp_path / "absent.npz", trajectory_weights=temporal)
    assert app.read_bytes() == before
    with pytest.raises(SystemExit):
        main([*flags, "--out", str(detector)])
    assert detector.read_bytes() == b"selected detector"


def test_portable_fit_defaults_are_optional_and_reversible(tmp_path, monkeypatch):
    from nmr_viewer.bundle import main

    detector = tmp_path / "weights.npz"
    detector.write_bytes(b"fixture")
    app = tmp_path / "custom.pyz"
    flags = [
        "--weights",
        str(detector),
        "--trajectory-weights",
        str(detector),
        "--out",
        str(app),
    ]
    options = [
        "--confidence",
        "0.4",
        "--score-threshold",
        "0.46",
        "--residual-threshold",
        "0.15",
        "--departure-ppm",
        "0.002",
        "0.0075",
        "--adaptive-departure",
        "--line-correction",
        "0.06",
    ]
    main([*flags, *options])
    with ZipFile(app) as bundle:
        defaults = json.loads(bundle.read("nmr_viewer/fit.json"))
    assert defaults["departure_ppm"] == [0.002, 0.0075]
    assert defaults["adaptive_departure"] is True
    before = app.read_bytes()
    main([*flags, *options])
    assert app.read_bytes() == before
    for bad in (
        ["--confidence", "1"],
        ["--score-threshold", "nan"],
        ["--adaptive-departure"],
    ):
        with pytest.raises(SystemExit):
            main([*flags, *bad])
        assert app.read_bytes() == before

    result = []
    monkeypatch.setattr(handoff, "bundled_defaults", lambda: defaults)
    monkeypatch.setattr(handoff, "run", result.append)
    handoff.main(["example.ft1"])
    handoff.main(["example.ft1", "--confidence", "0.3"])
    handoff.main(["example.ft1", "--standard-fit", "--score-threshold", "0.6"])
    assert result[0].confidence == 0.4
    assert result[0].line_correction == 0.06
    assert result[1].confidence == 0.3
    assert result[1].score_threshold == 0.46
    assert result[1].residual_threshold == 0.15
    assert result[2].confidence == 0.5
    assert result[2].score_threshold == 0.6
    assert not result[2].adaptive_departure
    assert result[2].line_correction is result[2].departure_ppm is None


@networks
def test_portable_predictor_in_an_isolated_interpreter(tmp_path):
    pytest.importorskip("torch")
    app = build(tmp_path / "predict.pyz")
    with ZipFile(app) as bundle:
        assert "nmr_learning/trajectory.npz" in bundle.namelist()
        assert "nmr_learning/detector.npz" in bundle.namelist()
        assert not any(
            name.endswith((".ft1", ".list", ".csv")) for name in bundle.namelist()
        )
    scan = tmp_path / "detached.ft1"
    truth, _ = write_scan(scan, mode="echo", bend=1)
    subprocess.run(
        [sys.executable, "-I", app.name, scan.name, "--frames", "0,32,63"],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
    folder = tmp_path / "detached_reconstructed"
    rows, panel = load_output(folder)
    assert (folder / "README.md").read_bytes() == Path("docs/handoff.md").read_bytes()
    check_png(folder / "keypoints.png")
    assert not (folder / "shifts.png").exists()
    assert not (folder / "references.csv").exists()
    assert panel["meta"]["mode"] == "echo"
    assert not panel["meta"]["carriers"]
    assert panel["meta"]["flexible"]
    assert float(rows[32]["n_ppm"]) == pytest.approx(truth[32, 1], abs=0.03)
    assert float(rows[32]["n_ppm"]) > float(rows[-1]["n_ppm"])
    h, n, plane = read_plane(folder / "reconstructed.ft2")
    assert plane.shape == (1024, 140)
    raw = read_ft1(scan, "auto")
    np.testing.assert_allclose(h, raw.proton(np.arange(140)), atol=1e-6)
    assert n[512] == pytest.approx(raw.n_carrier)
    r = np.corrcoef(plane.ravel(), raw.conventional().ravel())[0, 1]
    assert r > 0.85
    assert panel["meta"]["ft2_r"] == pytest.approx(r, abs=1e-6)
    with (folder / "frames.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    assert len(frames) == len(rows) == 64
    assert len(list((folder / "keypoints").glob("*.ft2"))) == 3
    maxima = []
    for j, (frame, sample) in enumerate(zip(frames, rows, strict=True)):
        assert frame["measured"] == sample["measured"]
        assert float(frame["fraction"]) == float(sample["fraction"])
        assert (frame["hot"] == "True") == (j == 63)
        path = folder / frame["peak_list"]
        label, w1, w2, note = path.read_text().splitlines()[2].split()
        assert label == "?-?" and note == "track=1"
        assert float(w1) == pytest.approx(float(sample["n_ppm"]), abs=5.1e-9)
        assert float(w2) == pytest.approx(float(sample["h_ppm"]), abs=5.1e-9)
        if j not in (0, 32, 63):
            assert not frame["ft2"]
            continue
        assert folder / frame["ft2"] == path.with_suffix(".ft2")
        x, y, image = read_plane(folder / frame["ft2"])
        np.testing.assert_array_equal(x, h)
        np.testing.assert_array_equal(y, n)
        row, col = np.unravel_index(image.argmax(), image.shape)
        assert x[col] == pytest.approx(float(w2), abs=0.501 * (x[0] - x[1]))
        assert y[row] == pytest.approx(float(w1), abs=0.501 * (y[0] - y[1]))
        maxima.append(image.max())
    assert maxima[1] < 0.4 * min(maxima[0], maxima[2])


def test_sparky_orders_atoms_and_keeps_source_labels(tmp_path):
    labels = ["M42N-H", "D3H-N", "W45HE1-NE1", "", "E67H-H"]
    tracks = [
        dict(track=i, assignment=name, h=[8 + i / 10], n=[118 + i])
        for i, name in enumerate(labels, 1)
    ]
    path = tmp_path / "t000.list"
    write_sparky(path, tracks, 0)
    assert read_list(path) == {
        "M42N-H": (8.1, 119),
        "D3N-H": (8.2, 120),
        "W45NE1-HE1": (8.3, 121),
    }
    text = path.read_text()
    assert "track=2 source=D3H-N" in text
    assert "track=3 source=W45HE1-NE1" in text
    assert text.count("?-?") == 2
    assert "track=5 source=E67H-H" in text


def test_batch_can_use_only_the_start_even_if_a_target_exists(tmp_path, monkeypatch):
    scan = Experiment("GB3", tmp_path / "changing", "linear", 25, 30)
    lists = tmp_path / "listy"
    lists.mkdir()
    start = lists / "25_stable_assigned.list"
    start.write_text("A 118 8\n")
    hot = lists / "30_stable_assigned.list"
    inputs = []

    def record(args, *, experiment):
        assert experiment == scan
        inputs.append((args.start_list, args.hot_list))
        return {"meta": {}}

    monkeypatch.setattr(handoff, "run", record)
    run_scan(scan, tmp_path, [])
    hot.write_text("A 118 8.1\n")
    run_scan(scan, tmp_path, [], start_only=True)
    run_scan(scan, tmp_path, [])
    assert inputs == [(start, None), (start, None), (start, hot)]


@networks
def test_zipapp_with_one_list_names_reconstructed_peaks(tmp_path):
    pytest.importorskip("torch")
    app = build(tmp_path / "predict.pyz")
    scan = tmp_path / "scan.ft1"
    truth, _ = write_scan(scan)
    start = tmp_path / "initial.list"
    h, n = truth[0]
    start.write_text(f"N35N-H {n} {h}\n")
    subprocess.run(
        [
            sys.executable,
            "-I",
            app.name,
            scan.name,
            "--start-list",
            start.name,
            "--frames",
            "0,63",
            "--out",
            "named",
        ],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
    folder = tmp_path / "named"
    rows, panel = load_output(folder)
    assert {r["assignment"] for r in rows} == {"N35N-H"}
    assert panel["meta"]["named"] == 1
    assert not panel["meta"]["has_target"]
    assert not (folder / "shifts.png").exists()
    for frame in [0, 63]:
        marker = read_list(folder / f"keypoints/t{frame:03d}.list")
        assert marker["N35N-H"] == pytest.approx(
            (float(rows[frame]["h_ppm"]), float(rows[frame]["n_ppm"]))
        )


def test_snapshot_schedule_covers_heating_and_cooling():
    assert requested_frames("auto", 4) is None
    assert requested_frames("all", 4) == [0, 1, 2, 3]
    assert requested_frames("2,0,2", 4) == [0, 2]
    for invalid in ("-1", "4", "1.5", "1,", ""):
        with pytest.raises(ValueError, match="--frames"):
            requested_frames(invalid, 4)
    assert frame_indices(np.linspace(0, 1, 64), 63) == [0, 16, 32, 47, 63]
    cycle = np.r_[np.linspace(0, 1, 9), np.linspace(1, 0, 25)[1:]]
    assert frame_indices(cycle, 8) == [0, 2, 4, 6, 8, 14, 16, 20, 24, 26, 32]


@networks
def test_batch_and_reference_comparison(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from nmr_viewer import reconstruction_report as comparison

    scan = tmp_path / "example"
    scan.mkdir()
    truth, _ = write_scan(scan / "test.ft1", mode="echo")
    (scan / "acqu2s").write_text("##$FnMODE= 6\n")
    lists = tmp_path / "listy"
    lists.mkdir()
    for temp, (h, n) in zip([25, 30], truth[[0, -1]], strict=True):
        (lists / f"{temp}_stable_assigned.list").write_text(f"K6N-H {n} {h}\n")
    exp = Experiment("GB3", scan, "linear", 25, 30)
    root = new_handoff(tmp_path / "fits")
    assert re.fullmatch(r"HSQC_\d{8}T\d{6}Z", root.name)
    panel = run_scan(exp, root, ["--reconstruct"])
    combine(root, [panel])
    (summary,) = read_csv(root / "summary.csv")
    assert summary["matched"] == "1"
    assert summary["listed"] == summary["named"] == "1"
    assert summary["ambiguous"] == "0"
    assert summary["experiment"] == "GB3/example"
    assert panel["meta"]["directory"] == exp.name
    _, local = load_output(root / exp.name)
    assert local["meta"]["experiment"] == exp.name
    assert "directory" not in local["meta"]

    # Original acquisition files can have nitrogen on the horizontal axis.
    measured = read_ft1(scan).conventional().T
    header = np.zeros(512)
    header[[9, 99, 106, 219, 220, 221]] = [2, 1024, 1, 140, 1, 1]
    np.r_[header, measured.ravel()].astype("<f4").tofile(scan / "example.ft2")
    monkeypatch.setattr(comparison, "read_catalog", lambda *args: [exp])
    package(root, [panel])
    check_guide(root, root / exp.name)
    with ZipFile(root.with_suffix(".zip")) as archive:
        assert archive.testzip() is None
        for path in root.rglob("*"):
            if path.is_file():
                assert (
                    archive.read(path.relative_to(root.parent).as_posix())
                    == path.read_bytes()
                )
    (row,) = read_csv(root / "comparison.csv")
    assert row["assignment"] == "K6N-H"
    assert float(row["reference_r"]) == pytest.approx(float(summary["ft2_r"]), abs=1e-6)
    assert row["frames"].split()[::2] == ["t000", "t063"]
    assert (root / "comparison.pdf").read_bytes().startswith(b"%PDF")


def test_gb1_calibration_follows_the_data_not_the_name(tmp_path):
    known = GB1_ROOT / "gNhsqc_50stC_unstable.fid" / "test.ft1"
    if not known.is_file():
        pytest.skip("GB1 spectra not installed")
    copied = tmp_path / "new_name.ft1"
    shutil.copyfile(known, copied)
    assert is_calibrated_gb1(copied)
    with copied.open("ab") as stream:
        stream.write(b"changed")
    assert not is_calibrated_gb1(copied)


@pytest.mark.parametrize(
    "extra",
    [
        ["one.list"],
        ["--hot-list", "missing.list"],
        ["one.list", "--start-list", "second.list"],
        ["--confidence", "1"],
        ["--confidence", "nan"],
        ["--score-threshold", "0"],
        ["--score-threshold", "1"],
        ["--residual-threshold", "0"],
        ["--adaptive-departure"],
        ["--line-correction", "-0.06"],
        ["--departure-ppm", "-1", "0"],
        ["--departure-ppm", "0", "nan"],
        ["--min-bend-hz", "-1"],
        ["--min-bend-hz", "inf"],
    ],
)
def test_bad_arguments_are_reported_before_inference(tmp_path, extra):
    file = tmp_path / "scan.ft1"
    file.touch()
    with pytest.raises(SystemExit) as exc:
        handoff.main([str(file), *extra])
    assert exc.value.code == 2
    assert list(tmp_path.iterdir()) == [file]
