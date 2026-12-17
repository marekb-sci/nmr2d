"""End-to-end checks for the files a scientist opens after a fit."""

import csv
import gzip
import json
import sys

import numpy as np
import pytest

from nmr_tracks.__main__ import main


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


def invoke(tmp_path, monkeypatch, *extra):
    output = tmp_path / "out"
    argv = [
        "nmr_tracks",
        "fit",
        str(tmp_path),
        "--out",
        str(output),
        "--start",
        "25",
        "--hot",
        "37.7",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    return output


def test_temperature_series_and_output_files(tmp_path, monkeypatch):
    g = write_acquisition(tmp_path, 30)
    (tmp_path / "start.list").write_text("A2N-H 118 9.35\n")
    (tmp_path / "hot.list").write_text("A2N-H 118.30 9.47\n")
    output = invoke(
        tmp_path,
        monkeypatch,
        "--temperatures",
        str(tmp_path / "temperature.txt"),
        "--start-list",
        str(tmp_path / "start.list"),
        "--hot-list",
        str(tmp_path / "hot.list"),
        "--h-drift-ppb",
        "5.95",
    )
    with (output / "peaks.csv").open() as stream:
        (peak,) = csv.DictReader(stream)
    assert peak["assignment"] == "A2N-H"
    assert float(peak["delta_h"]) == pytest.approx(0.12, abs=0.004)
    assert float(peak["delta_n"]) == pytest.approx(0.3, abs=0.02)
    assert float(peak["delta_h_corrected"]) == pytest.approx(
        float(peak["delta_h"]) - 0.075565
    )
    assert peak["fold_rms_delta_h"] == ""
    with gzip.open(output / "trajectories.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(g)
    for i, row in enumerate(rows):
        assert int(row["increment"]) == i
        assert row["experiment"] == peak["experiment"] and row["track"] == peak["track"]
        assert float(row["nominal_c"]) == pytest.approx(25 + g[i] * 12.7)
        assert float(row["h_ppm"]) == pytest.approx(
            float(peak["h_start"]) + g[i] * float(peak["delta_h"])
        )
        assert float(row["h_corrected_ppm"]) == pytest.approx(
            float(row["h_ppm"]) - g[i] * 0.075565
        )
    text = (output / "index.html").read_text()
    (panel,) = json.loads(
        text.split('<script id="data" type="application/json">')[1].split("</script>")[
            0
        ]
    )
    assert panel["meta"]["within"] == 1
    assert panel["meta"]["profile"] == "provided"
    assert panel["tracks"][0]["refs"] == [[25, 9.35, 118], [37.7, 9.47, 118.30]]


def test_trained_detector_with_measured_temperatures_and_no_lists(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    g = write_acquisition(tmp_path, 30)
    output = invoke(
        tmp_path,
        monkeypatch,
        "--temperatures",
        str(tmp_path / "temperature.txt"),
        "--weights",
        "learning/detector.npz",
        "--folds",
        "3",
    )
    with (output / "summary.csv").open() as stream:
        (run,) = csv.DictReader(stream)
    assert run["method"] == "neural_refined" and run["profile"] == "provided"
    assert int(run["named"]) == 0
    with (output / "peaks.csv").open() as stream:
        peak = next(csv.DictReader(stream))
    assert float(peak["fold_recovery"]) == 1
    assert float(peak["neural_score"]) >= float(run["score_threshold"])
    with gzip.open(output / "trajectories.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["track"] == peak["track"]]
    h = [float(r["h_ppm"]) for r in rows]
    n = [float(r["n_ppm"]) for r in rows]
    np.testing.assert_allclose(h, 9.35 + 0.12 * g, atol=0.005)
    np.testing.assert_allclose(n, 118 + 0.3 * g, atol=0.03)


def test_no_peaks_still_writes_headers(tmp_path, monkeypatch):
    write_acquisition(tmp_path, 0)
    output = invoke(tmp_path, monkeypatch, "--profile", "linear", "--min-height", "10")
    for name in ["peaks", "validation"]:
        with (output / f"{name}.csv").open() as stream:
            reader = csv.DictReader(stream)
            assert "assignment" in reader.fieldnames and not list(reader)
    with gzip.open(output / "trajectories.csv.gz", "rt") as stream:
        assert len(stream.readlines()) == 1


@pytest.mark.parametrize("direct", [True, False])
def test_temporal_network_cli(tmp_path, monkeypatch, direct):
    pytest.importorskip("torch")
    g = write_acquisition(tmp_path, 30)
    options = ["--neural-only"] if direct else []
    folder = invoke(
        tmp_path,
        monkeypatch,
        "--temperatures",
        str(tmp_path / "temperature.txt"),
        "--weights",
        "learning/detector.npz",
        "--trajectory-weights",
        "learning/temporal/trajectory.npz",
        *options,
    )
    with (folder / "summary.csv").open() as stream:
        (run,) = csv.DictReader(stream)
    assert run["method"] == ("temporal" if direct else "temporal_refined")
    assert run["flexible"] == "True" and int(run["hot_increment"]) == len(g) - 1
    with gzip.open(folder / "trajectories.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["track"] == "1"]
    assert len(rows) == len(g)
    assert ("network_height" in rows[0]) == (not direct)
    assert all(r["measured"] == "True" and r["fold_rms_height"] == "" for r in rows)
    h = [float(r["h_ppm"]) for r in rows]
    n = [float(r["n_ppm"]) for r in rows]
    np.testing.assert_allclose(h, 9.35 + 0.12 * g, atol=0.01)
    np.testing.assert_allclose(n, 118 + 0.3 * g, atol=0.1)


@pytest.mark.parametrize(
    "extra",
    [
        ["--folds", "1"],
        ["--h-drift-ppb", "nan"],
        ["--hot-list", "missing.list"],
        ["--hot", "20"],
        ["--h-range", "2", "4"],
        ["--min-height", "-1"],
        ["--trajectory-weights", "learning/temporal/trajectory.npz"],
        ["--weights", "learning/detector.npz", "--trajectory-weights", "absent.npz"],
        ["--weights", "learning/detector.npz", "--neural-only", "--flexible"],
    ],
)
def test_bad_options(tmp_path, monkeypatch, extra):
    write_acquisition(tmp_path, 10)
    with pytest.raises(SystemExit) as exc:
        invoke(tmp_path, monkeypatch, "--profile", "linear", *extra)
    assert exc.value.code == 2


def test_batch_with_controls_but_no_lists(tmp_path, monkeypatch):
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
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nmr_tracks",
            "batch",
            "--root",
            str(root),
            "--catalog",
            str(catalog),
            "--out",
            str(out),
            "--workers",
            "1",
            "--folds",
            "0",
        ],
    )
    main()
    with (out / "groups.csv").open() as stream:
        groups = {r["group"]: r for r in csv.DictReader(stream)}
    assert groups["changing"]["scans"] == "1"
    assert groups["stable"]["scans"] == "2"
    assert groups["GB3"]["assigned"] == "0"
    assert groups["GB3"]["mean_moving_score"] == ""
    with (out / "repeatability.csv").open() as stream:
        assert not list(csv.DictReader(stream))
    text = (out / "index.html").read_text()
    assert text.count('"contours":') == 2
