"""Verify the measured backgrounds and the two views of each experimental scan."""

import csv
import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from nmr_tracks import Spectrum
from nmr_tracks.evaluation import records
from nmr_tracks.keypoints import contours, pixels
from nmr_tracks.references import stable_plane
from nmr_tracks.shifts import SCORE

MAPS = Path("learning/keypoints")
SHIFTS = Path("learning/shifts")
SOURCES = [Path("learning/gb1"), Path("learning/paths")]


def test_peak_is_inside_the_measured_contour_at_its_ppm_coordinates():
    rows = np.arange(64)[:, None]
    profile = 20 / (1 + ((np.arange(180) - 74) / 1.8) ** 2)
    signal = np.exp(2j * np.pi * rows * 5 / 64) * profile
    spectrum = Spectrum(signal, 9.2, 0.01, 117, 0.5, 2100, 0)
    plane = stable_plane(spectrum)
    bounds = dict(h_left=9.0, h_right=7.6, n_bottom=plane.n[0], n_top=plane.n[-1])
    peak = pixels([spectrum.proton(74), spectrum.nitrogen(5)], bounds)
    levels, paths = contours(plane, bounds)
    assert peak[0] < 128 and peak[1] < 128
    assert np.all(np.diff(levels) > 0)
    for level in paths:
        line = np.array(level[0]).reshape(-1, 2)
        assert np.all(line.min(axis=0) < peak) and np.all(line.max(axis=0) > peak)
        np.testing.assert_allclose(
            (line.max(axis=0) + line.min(axis=0)) / 2, peak, atol=0.01
        )


def test_map_and_scatter_matches_are_identical():
    summary = records(MAPS, "summary")
    plots = records(SHIFTS, "summary")
    assert len(summary) == len(plots) == 80
    for row, plot in zip(summary, plots, strict=True):
        assert all(row[k] == plot[k] for k in plot if k != "pdf")
        image = MAPS / row["png"]
        with image.open("rb") as stream:
            assert struct.unpack(">II", stream.read(24)[16:24]) == (2880, 1170)
        assert (MAPS / row["pdf"]).is_file()
    fields = ("experiment", "mode", "assignment", "track")
    matches = {tuple(p[k] for k in fields) for p in records(SHIFTS, "matches")}
    points = records(MAPS, "keypoints")
    assert len(points) == sum(
        int(r["eligible_gt"]) + int(r["predictions"]) for r in plots
    )
    for source in ("gt", "predictions"):
        rows = [r for r in points if r["source"] == source and r["matched"] == "True"]
        assert len(rows) == len(matches)
        assert matches == {tuple(p[k] for k in fields) for p in rows}


def test_gallery_has_all_endpoints_paths_and_contours():
    text = (MAPS / "index.html").read_text()
    scans = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert len(scans) == 40
    assert "Confidence &gt; 0.5" in text
    for scene in scans:
        bounds = scene["bounds"]
        assert scene["contours"][0]
        assert len(scene["contours"]) == len(scene["levels"])
        for mode, view in scene["views"].items():
            r = view["summary"]
            assert r["experiment"] == scene["experiment"]
            assert r["confidence_threshold"] == (SCORE if mode == "filtered" else None)
            assert r["eligible_gt"] == len(view["gt"])
            assert r["predictions"] == len(view["predictions"])
            for group in (view["gt"], view["predictions"]):
                xy = np.array([p["xy"] for p in group]).reshape(-1, 2)
                ppm = np.array([p["ppm"] for p in group]).reshape(-1, 2)
                assert xy.min() >= 0 and xy.max() <= 255
                np.testing.assert_allclose(xy, pixels(ppm, bounds))
                assert sum(p["matched"] for p in group) == r["matched"]
            for p in view["predictions"]:
                path = scene["paths"][str(p["track"])]
                assert len(path) == 2 * (r["hot_increment"] + 1)
                assert path[:2] + path[-2:] == pytest.approx(p["xy"], abs=0.00051)


def test_filtered_data_preserve_all_qualifying_tracks_and_cooling():
    assert SCORE == 0.5

    def key(row):
        return row["experiment"], row["track"]

    kept = [
        p
        for p in records(MAPS, "keypoints")
        if p["mode"] == "filtered" and p["source"] == "predictions"
    ]
    predicted = {key(p): p for p in records(MAPS, "predictions")}
    source = {
        key(p): p
        for root in SOURCES
        for p in records(root, "peaks")
        if float(p["neural_score"]) > 0.5
    }
    assert len(predicted) == len(kept)
    assert set(predicted) == set(source) == {key(p) for p in kept}
    for row in kept:
        p = predicted[key(row)]
        assert p["assignment"] == row["assignment"]
        assert p["start_assignment"] == source[key(row)]["assignment"]
        assert p["neural_score"] == source[key(row)]["neural_score"]
        assert p["matched"] == row["matched"]
    count = {key: 0 for key in predicted}
    with gzip.open(MAPS / "trajectories.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            pair = key(r)
            p = predicted[pair]
            assert int(r["increment"]) == count[pair]
            assert r["assignment"] == p["assignment"]
            assert r["neural_score"] == p["neural_score"]
            if count[pair] == 0:
                assert r["h_ppm"] == p["h_start"] and r["n_ppm"] == p["n_start"]
            count[pair] += 1
    lengths = {
        r["experiment"]: int(r["pairs"]) for f in SOURCES for r in records(f, "summary")
    }
    assert all(v == lengths[name] for (name, _), v in count.items())
