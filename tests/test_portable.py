"""Verify the comparison of list-free ZIP application results with saved fits."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from benchmarks.robustness.portable import check_package, compare


def test_portable_package_requires_both_weights_and_defaults(tmp_path):
    path = tmp_path / "test.pyz"
    overrides = dict(
        confidence=0.3, score_threshold=0.46, departure_ppm=[0.002, 0.0075]
    )
    with ZipFile(path, "w") as archive:
        archive.writestr("nmr_learning/detector.npz", b"d")
        archive.writestr("nmr_learning/trajectory.npz", b"t")
        archive.writestr("nmr_viewer/fit.json", json.dumps(overrides))
    settings = dict(
        detector=hashlib.sha256(b"d").hexdigest(),
        temporal=hashlib.sha256(b"t").hexdigest(),
        threshold=0.46,
        departure_ppm=[0.002, 0.0075],
        points=None,
    )
    assert check_package(path, settings) == 0.3
    with pytest.raises(ValueError, match="temporal"):
        check_package(path, dict(settings, temporal="stale"))
    with pytest.raises(ValueError, match="defaults"):
        check_package(path, dict(settings, threshold=0.5))
    standard = dict(settings, threshold=None, departure_ppm=None)
    assert check_package(path, standard, standard_fit=True) == 0.5
    with pytest.raises(ValueError, match="defaults"):
        check_package(path, settings, standard_fit=True)
    with pytest.raises(ValueError, match="detector"):
        check_package(path, dict(standard, detector="stale"), standard_fit=True)


def test_portable_replay_checks_cutoff_order_and_all_rows():
    item = dict(track=4, neural_score=0.7, h=[9, 8], n=[122, 118], height=[6, 3])
    reference = dict(tracks=[dict(item, track=1, neural_score=0.3), item])
    rows = [
        dict(track="4", increment=0, h_ppm="9", n_ppm=122, height_noise_units=6),
        dict(track="4", increment=1, h_ppm="8", n_ppm=118, height_noise_units=3.00001),
    ]
    values = compare(reference, rows, 0.3)
    assert values["tracks"] == 1 and values["positions"] == 2
    assert values["max_abs_height_noise_units"] == pytest.approx(1e-5)
    for wrong in (rows[::-1], rows[:1], rows * 2):
        with pytest.raises(ValueError, match="IDs"):
            compare(reference, wrong, 0.3)
    for value in (8.5, "nan", "inf"):
        rows[-1]["h_ppm"] = value
        with pytest.raises(ValueError, match="h_ppm"):
            compare(reference, rows, 0.3)
