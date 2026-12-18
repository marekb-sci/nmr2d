"""Single-peak FT1 checks through the public analysis scripts."""

import json

import numpy as np
import pytest
from local_data import detector, networks

import evaluate
import pair
import predict
import view
from nmr_tracks.artifacts import read_csv, read_scan


def write_acquisition(folder, height):
    n, width = 64, 256
    head = np.zeros(512)
    head[[2, 9, 56, 67, 99, 100, 101, 119, 218, 219, 220, 229]] = [
        2.345,
        2,
        1,
        117,
        width,
        1536,
        4800,
        600,
        60,
        n,
        1,
        2100,
    ]
    j = np.arange(n)
    g = (j / (n - 1)) ** 1.25
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(2 * n, width))
    offset = (np.arange(width) - (120 - 12 * g[:, None])) / 1.8
    phase = 2 * np.pi * j * (1 + 0.3 * g) / 35
    trace = -1j * (height * np.exp(1j * phase))[:, None] / (1 + offset**2)
    rows[::2] += trace.real
    rows[1::2] += trace.imag
    np.concatenate((head, rows.ravel())).astype("<f4").tofile(folder / "test.ft1")
    (folder / "acqu2s").write_text("##$FnMODE= 6\n")
    np.savetxt(folder / "temperature.txt", 25 + 12.7 * g)
    return g


def invoke(tmp_path, *extra):
    output = tmp_path / "raw"
    predict.main(
        [
            str(tmp_path),
            "--out",
            str(output),
            "--temperatures",
            str(tmp_path / "temperature.txt"),
            "--start",
            "25",
            "--hot",
            "37.7",
            *extra,
        ]
    )
    return read_scan(output, "raw")


def test_temperature_series_and_output_files(tmp_path):
    g = write_acquisition(tmp_path, 30)
    start, hot = tmp_path / "start.list", tmp_path / "hot.list"
    start.write_text("A2N-H 118 9.35\n")
    hot.write_text("A2N-H 118.30 9.47\n")
    scan = invoke(tmp_path, "--trajectory", "linear", "--physics")
    assert scan.meta["profile"] == "provided"
    np.testing.assert_allclose(scan.meta["fraction"], g)
    (peak,) = scan.tracks
    assert not peak["assignment"]
    assert peak["h"][-1] - peak["h"][0] == pytest.approx(0.12, abs=0.004)
    assert peak["n"][-1] - peak["n"][0] == pytest.approx(0.3, abs=0.02)
    for axis in ("h", "n"):
        first, last = peak[axis][0], peak[axis][-1]
        np.testing.assert_allclose(peak[axis], first + g * (last - first))

    paired, output, viewer = (tmp_path / d for d in ("paired", "evaluation", "viewer"))
    pair.run(tmp_path / "raw", paired, start)
    evaluate.run(paired, output, hot)
    assert not list(tmp_path.rglob("*.html"))
    (row,) = read_csv(output / "comparisons.csv")
    assert row["assignment"] == "A2N-H" and row["status"] == "within"
    assert float(row["predicted_h_hz"]) == pytest.approx(0.12 * 600, abs=2.4)
    assert float(row["predicted_n_hz"]) == pytest.approx(0.3 * 60, abs=1.2)
    view.main([str(paired), "--hot-list", str(hot), "--out", str(viewer)])
    text = (viewer / "index.html").read_text()
    (panel,) = json.loads(
        text.split('type="application/json">')[1].split("</script>")[0]
    )
    assert panel["meta"]["profile"] == "provided"
    assert panel["tracks"][0]["refs"] == [[0, 9.35, 118], [63, 9.47, 118.30]]


@detector
def test_trained_detector_with_measured_temperatures_and_no_lists(tmp_path):
    pytest.importorskip("torch")
    g = write_acquisition(tmp_path, 30)
    scan = invoke(
        tmp_path, "--trajectory", "linear", "--weights", "learning/detector.npz"
    )
    assert scan.meta["method"] == "neural_refined"
    assert scan.meta["profile"] == "provided"
    assert "assignment" not in scan.fields
    peak = scan.tracks[0]
    assert peak["neural_score"] > scan.meta["confidence"]
    np.testing.assert_allclose(peak["h"], 9.35 + 0.12 * g, atol=0.005)
    np.testing.assert_allclose(peak["n"], 118 + 0.3 * g, atol=0.03)


def test_no_peaks_still_writes_headers(tmp_path):
    write_acquisition(tmp_path, 0)
    scan = invoke(tmp_path, "--mode", "echo", "--physics", "--min-height", "10")
    assert scan.tracks == []
    path = tmp_path / "raw" / "trajectories.csv"
    assert path.read_text().splitlines() == [",".join(scan.fields)]


@pytest.mark.parametrize("direct", [True, False])
@networks
def test_temporal_network_cli(tmp_path, direct):
    pytest.importorskip("torch")
    g = write_acquisition(tmp_path, 30)
    options = ["--neural-only"] if direct else []
    scan = invoke(
        tmp_path,
        "--trajectory",
        "curved",
        "--weights",
        "learning/detector.npz",
        "--trajectory-weights",
        "learning/temporal/trajectory.npz",
        *options,
    )
    assert scan.meta["method"] == ("temporal" if direct else "temporal_refined")
    assert scan.meta["hot_increment"] == len(g) - 1
    assert all(scan.meta["measured"])
    peak = scan.tracks[0]
    np.testing.assert_allclose(peak["h"], 9.35 + 0.12 * g, atol=0.01)
    np.testing.assert_allclose(peak["n"], 118 + 0.3 * g, atol=0.1)


@pytest.mark.parametrize(
    "extra",
    [
        ["--confidence", "1"],
        ["--min-bend-hz", "nan"],
        ["--hot-list", "missing.list"],
        ["--hot", "20"],
        ["--h-range", "2", "4", "--physics"],
        ["--min-height", "-1"],
        ["--trajectory", "linear", "--trajectory-weights", "temporal.npz"],
        ["--weights", "learning/detector.npz", "--trajectory-weights", "absent.npz"],
        ["--neural-only", "--amplitude", "constant"],
        ["--physics", "--neural-only"],
        ["--profile", "linear"],
    ],
)
def test_bad_options(tmp_path, extra):
    write_acquisition(tmp_path, 10)
    with pytest.raises(SystemExit) as exc:
        invoke(tmp_path, *extra)
    assert exc.value.code == 2


def test_batch_with_controls_but_no_lists(tmp_path):
    root = tmp_path / "ETH"
    for folder in ("cold", "ramp", "hot"):
        directory = root / "GB3_VT" / folder
        directory.mkdir(parents=True)
        write_acquisition(directory, 30)
    catalog = tmp_path / "experiments.csv"
    catalog.write_text(
        "protein,directory,profile,start_c,hot_c\n"
        "GB3,cold,linear,25,25\n"
        "GB3,ramp,linear,25,30\n"
        "GB3,hot,linear,30,30\n"
    )
    out = tmp_path / "batch"
    predict.main(
        [
            "--root",
            str(root),
            "--catalog",
            str(catalog),
            "--physics",
            "--trajectory",
            "linear",
            "--out",
            str(out),
            "--workers",
            "2",
        ]
    )
    rows = read_csv(out / "scans.csv")
    assert [r["control"] for r in rows] == ["True", "False", "True"]
    assert all(r["stage"] == "raw" and r["tracks"] == "1" for r in rows)
    assert not list(out.rglob("*.html"))
    viewer = tmp_path / "viewer"
    view.main([str(out), "--out", str(viewer)])
    text = (viewer / "index.html").read_text()
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert len(data) == 3 and not any(p["meta"]["named"] for p in data)
