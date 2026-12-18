"""Verify the measured backgrounds and the two views of each experimental scan."""

import json
import struct

import numpy as np
import pytest

from nmr_tracks import Spectrum
from nmr_tracks.artifacts import read_csv, read_scan
from nmr_tracks.references import stable_plane
from nmr_viewer import galleries
from nmr_viewer.keypoints import contours, pixels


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


def test_maps_and_correlations_show_the_same_pairs(gallery_run):
    maps = gallery_run / "galleries/maps"
    shifts = gallery_run / "galleries/shifts"
    summary = read_csv(maps / "summary.csv")
    plots = read_csv(shifts / "summary.csv")
    assert len(summary) == len(plots) == 2
    for row, plot in zip(summary, plots, strict=True):
        assert all(row[k] == plot[k] for k in plot if k != "pdf")
        with (maps / row["png"]).open("rb") as stream:
            assert struct.unpack(">II", stream.read(24)[16:24]) == (2880, 1170)
        assert (maps / row["pdf"]).is_file()
    fields = ("experiment", "mode", "assignment", "track")
    matches = {tuple(p[k] for k in fields) for p in read_csv(shifts / "matches.csv")}
    points = read_csv(maps / "keypoints.csv")
    assert len(points) == sum(
        int(r["eligible_gt"]) + int(r["predictions"]) for r in plots
    )
    for source in ("gt", "predictions"):
        rows = [r for r in points if r["source"] == source and r["matched"] == "True"]
        assert len(rows) == len(matches)
        assert matches == {tuple(p[k] for k in fields) for p in rows}


def test_maps_show_every_qualifying_path_in_display_pixels(gallery_run):
    path = gallery_run / "galleries/maps/index.html"
    text = path.read_text()
    (scene,) = json.loads(
        text.split('type="application/json">')[1].split("</script>")[0]
    )
    assert text.index('value="start_only"') < text.index('value="retrospective"')
    bounds = scene["bounds"]
    assert scene["contours"][0]
    assert len(scene["contours"]) == len(scene["levels"])
    scan = read_scan(gallery_run / "paired")
    assert len(scene["paths"]) == len(scan.tracks)
    for view in scene["views"].values():
        r = view["summary"]
        assert r["experiment"] == scene["experiment"]
        assert r["eligible_gt"] == len(view["gt"]) == 13
        assert r["predictions"] == len(view["predictions"]) == 15
        for group in (view["gt"], view["predictions"]):
            xy = np.array([p["xy"] for p in group]).reshape(-1, 2)
            ppm = np.array([p["ppm"] for p in group]).reshape(-1, 2)
            assert xy.min() >= 0 and xy.max() <= 255
            np.testing.assert_allclose(xy, pixels(ppm, bounds))
            assert sum(p["matched"] for p in group) == r["matched"]
        for p in view["predictions"]:
            coords = scene["paths"][str(p["track"])]
            assert len(coords) == 2 * (r["hot_increment"] + 1)
            assert coords[:2] + coords[-2:] == pytest.approx(p["xy"], abs=0.00051)


@pytest.mark.parametrize(
    "file,field",
    [
        ("summary", "trajectory"),
        ("summary", "start_sha256"),
        ("summary", "increment"),
        ("comparisons", "track"),
        ("comparisons", "predicted_n"),
    ],
)
def test_maps_refuse_unrelated_scoring_tables(gallery_run, tmp_path, file, field):
    from nmr_tracks.artifacts import write_csv

    for table in ("summary", "comparisons"):
        rows = read_csv(gallery_run / "evaluation" / f"{table}.csv")
        if file == table:
            row = next(r for r in rows if table == "summary" or r["status"] == "within")
            row[field] = "999"
        write_csv(tmp_path / f"{table}.csv", rows)
    with pytest.raises(ValueError):
        list(galleries.endpoint_rows(gallery_run / "paired", tmp_path))


def test_background_requires_the_same_measurement(gallery_run, tmp_path):
    scan = read_scan(gallery_run / "paired")
    other = tmp_path / "another.ft1"
    other.write_bytes(b"unrelated file")
    with pytest.raises(ValueError, match="Changed FT1"):
        galleries.measured_plane(dict(scan.meta, source=str(other)))
