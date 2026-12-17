import numpy as np
import pytest

from nmr_tracks.experiments import read_catalog
from nmr_tracks.spectrum import read_ft1


def write_ft1(path, dtype="<f4"):
    n = 16
    head = np.zeros(512)
    head[[2, 9, 56, 67, 99, 100, 101, 119, 218, 219, 220, 229]] = [
        2.345,
        2,
        1,
        117,
        n,
        9600,
        -1800,
        600,
        60,
        n,
        1,
        2100,
    ]
    rows = np.arange(1, 1 + 2 * n * n).reshape(2 * n, n)
    np.concatenate((head, rows.ravel())).astype(dtype).tofile(path)
    return rows[::2] + 1j * rows[1::2]


@pytest.mark.parametrize("dtype", ["<f4", ">f4"])
@pytest.mark.parametrize("mode", ["states", "echo"])
def test_quadrature_and_ppm(tmp_path, dtype, mode):
    path = tmp_path / "test.ft1"
    z = write_ft1(path, dtype)
    s = read_ft1(path, mode, h_range=(-3.1, 12.1))
    assert s.proton(0) == 12
    assert s.proton(15) == -3
    assert s.nitrogen(0) == 117
    assert s.nitrogen(8) == 134.5
    assert s.t1[0] == (0.5 if mode == "states" else 0) / 2100
    if mode == "states":
        z[::2] *= -1
    else:
        z *= 1j
    np.testing.assert_allclose(s.signal * s.noise, z)


def test_incomplete_pairs(tmp_path):
    path = tmp_path / "test.ft1"
    write_ft1(path)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="Payload size"):
        read_ft1(path, "echo")


def test_varian_mode_from_processing_script_and_frame_override(tmp_path):
    z = write_ft1(tmp_path / "test.ft1")
    (tmp_path / "fid.com").write_text("var2pipe -yMODE Rance-Kay -xMODE Complex")
    s = read_ft1(tmp_path, h_range=(-4, 14), carriers=(1, 118))
    np.testing.assert_allclose(s.signal * s.noise, z)
    assert s.proton(0) == 13
    assert s.nitrogen(0) == 118
    assert s.t1[0] == 0
    with pytest.raises(ValueError, match="carrier"):
        read_ft1(tmp_path, carriers=(np.nan, 118))


@pytest.mark.parametrize("index", [67, 99, 100, 101, 218, 219, 229])
def test_invalid_axis(tmp_path, index):
    path = tmp_path / "test.ft1"
    write_ft1(path)
    words = np.fromfile(path, dtype="<f4")
    words[index] = np.inf
    words.tofile(path)
    with pytest.raises(ValueError, match="Invalid"):
        read_ft1(path, "echo")


def test_wrong_dimensions_and_trailing_bytes(tmp_path):
    path = tmp_path / "test.ft1"
    write_ft1(path)
    words = np.fromfile(path, dtype="<f4")
    words[221] = 1
    words.tofile(path)
    with pytest.raises(ValueError, match="untransformed"):
        read_ft1(path, "echo")
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="float32"):
        read_ft1(path, "echo")


@pytest.mark.parametrize("experiment", read_catalog(), ids=lambda e: e.name)
def test_against_supplied_nmrpipe_transform(experiment):
    folder = experiment.path
    if not (folder / "test.ft1").exists():
        pytest.skip("ETH spectra not installed")
    target = folder / f"{folder.name}.ft2"
    if not target.is_file():
        # The linear acquisitions use descriptive filenames unrelated to the
        # directory name. Exclude drift-corrected copies and .ft2 scratch files.
        (target,) = [
            p
            for p in folder.glob("*.ft2")
            if "corrected" not in p.name and not p.name.startswith(".")
        ]
    raw = np.fromfile(target, dtype="<f4")
    reference = raw[512:].reshape(-1, int(raw[99]))
    if reference.shape[1] == 1024:
        reference = reference.T
    assert reference.shape == (1024, 2048)
    s = read_ft1(folder, h_range=(-5, 14))
    early_phase = experiment.protein == "PDZ" and s.delay > 0
    restored = s.conventional(remove_delay_first=early_phase)
    error = np.linalg.norm(restored - reference)
    assert error / np.linalg.norm(reference) < 1e-6
