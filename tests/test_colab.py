"""Exercise the local Colab controller without contacting a VM or fitting weights."""

import fcntl
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import train
from nmr_learning.calibration import default_calibration
from nmr_learning.colab import SNAPSHOT
from nmr_learning.mixtures import settings


def invoke(tmp_path, monkeypatch, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--out", str(tmp_path), "--steps", "60", *args],
    )
    train.main()


@pytest.mark.parametrize(
    "flags",
    [
        ("--width", "0"),
        ("--network", "temporal", "--features", "no-chirps"),
        ("--simulation", "legacy", "--amplitude", "intrinsic"),
        ("--simulation", "legacy", "--calibration", "ignored.toml"),
        ("--simulation", "legacy", "--legacy-fraction", "0.5"),
        ("--amplitude", "intrinsic", "--legacy-fraction", "0.5"),
        ("--legacy-fraction", "0"),
        ("--legacy-fraction", "0.0001"),
        ("--legacy-fraction", "nan"),
    ],
)
def test_invalid_architecture_never_requests_a_runtime(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Colab launch"))
    with pytest.raises(SystemExit) as exc:
        invoke(tmp_path, monkeypatch, *flags)
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("temporal", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_only_python_sources_and_snapshot_are_packaged(
    tmp_path, monkeypatch, temporal, mixed
):
    def offline(*args, **kwargs):
        pytest.fail("Preparation should be entirely offline")

    monkeypatch.setattr(subprocess, "run", offline)
    flags = ["--network", "temporal"] if temporal else []
    if mixed:
        flags.extend(["--legacy-fraction", "0.25"])
    invoke(tmp_path, monkeypatch, "--prepare-only", *flags)
    with zipfile.ZipFile(tmp_path / "source.zip") as source:
        files = {
            "nmr_learning/__init__.py",
            "nmr_learning/features.py",
            "nmr_learning/calibration.py",
            "nmr_learning/acquisition.py",
            "nmr_learning/processing.py",
            "nmr_learning/kernels.py",
            "nmr_learning/stream.py",
            "nmr_learning/network.py",
            "nmr_learning/synthetic.py",
            "nmr_learning/matching.py",
            "nmr_learning/metrics.py",
            "nmr_learning/train.py",
        }
        if temporal:
            files.update(
                f"nmr_learning/{name}.py"
                for name in ("sequence", "sequence_data", "windows", "train_sequence")
            )
        if mixed:
            files.add("nmr_learning/mixtures.py")
        assert set(source.namelist()) == files | {SNAPSHOT}
        assert source.read(SNAPSHOT) == default_calibration().source
        assert source.read(SNAPSHOT) == (tmp_path / "calibration.toml").read_bytes()
        for name in files:
            assert source.read(name) == Path(name).read_bytes()
    script = (tmp_path / "run.py").read_text()
    compile(script, str(tmp_path / "run.py"), "exec")
    assert "'--steps', '60'" in script
    assert "'--simulation', 'calibrated'" in script
    assert "'--device', 'cuda'" in script
    assert f"'--calibration', '{SNAPSHOT}'" in script
    assert ("'--legacy-fraction', '0.25'" in script) == mixed
    if temporal:
        assert '"nmr_learning.train_sequence"' in script
        assert "'--batch-size', '96'" in script
        assert "'--seed', '29451'" in script


def test_prevent_duplicate_billing(tmp_path, monkeypatch):
    with (tmp_path / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as exc:
            invoke(tmp_path, monkeypatch, "--prepare-only")
        assert exc.value.code != 0
    assert not (tmp_path / "source.zip").exists()


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "upload",
        "exec",
        "download",
        "scenario",
        "calibration",
        "augmentation",
        "stop",
    ],
)
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("temporal", [False, True])
def test_colab_lifecycle(tmp_path, monkeypatch, failure, temporal, mixed):
    commands = []
    filename = "trajectory.npz" if temporal else "detector.npz"
    flags = ["--network", "temporal"] if temporal else []
    if mixed:
        flags.extend(["--legacy-fraction", "0.5"])

    def run(command, **kwargs):
        commands.append(command)
        if command[3] == failure:
            if kwargs.get("check"):
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 1)
        if command[3] == "download":
            seed = 29451 if temporal else 15021
            metrics = dict(
                steps=60,
                batch_size=96 if temporal else 32,
                train_seed=seed,
                validation_seed=seed + 1,
                test_seed=seed + 2,
                network="temporal" if temporal else "detector",
                trajectory="curved" if temporal else "linear",
                amplitude="constant" if failure == "scenario" else "variable",
                simulation="calibrated",
                width=64,
                features=None if temporal else "full",
                test={"f1": 0.76},
            )
            metrics.update(default_calibration().metadata(metrics["network"]))
            if mixed != (failure == "augmentation"):
                metrics["augmentation"] = settings(
                    0.5, metrics["batch_size"], "calibrated", "variable"
                )
            if failure == "calibration":
                metrics["calibration"]["sha256"] = "0" * 64
            with zipfile.ZipFile(command[-1], "w") as archive:
                archive.writestr(filename, b"fixture")
                archive.writestr("history.csv", "step\n60\n")
                archive.writestr("metrics.json", json.dumps(metrics))
                archive.writestr("external.py", "ignored")
        return subprocess.CompletedProcess(command, 0)

    def popen(command, **kwargs):
        commands.append(command)
        mock = MagicMock()
        job = mock.__enter__.return_value
        job.stdout = io.StringIO("step 1\nTraining complete\n")
        job.wait.return_value = job.returncode = int(failure == "exec")
        return mock

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    if failure:
        with pytest.raises(SystemExit) as exc:
            invoke(tmp_path, monkeypatch, *flags)
        assert exc.value.code != 0
        if failure in ("scenario", "calibration", "augmentation"):
            assert not (tmp_path / filename).exists()
    else:
        invoke(tmp_path, monkeypatch, *flags)
        assert (tmp_path / filename).read_bytes() == b"fixture"
        assert not (tmp_path / "external.py").exists()
        assert "step 1" in (tmp_path / "progress.log").read_text()
        assert filename in (tmp_path / "SHA256SUMS").read_text()
        assert "calibration.toml" in (tmp_path / "SHA256SUMS").read_text()
        with pytest.raises(SystemExit):
            invoke(tmp_path, monkeypatch, *flags)
    assert commands[0][3] == "new" and commands[0][-2:] == ["--gpu", "T4"]
    assert commands[-1][3] == "stop"
    assert all(c[4:6] == commands[0][4:6] for c in commands)
    assert all(c[:2] == ["colab", "--config"] for c in commands)
    assert all(not Path(c[2]).is_relative_to(tmp_path) for c in commands)
    assert sum(c[3] == "stop" for c in commands) == 1
    assert sum(c[3] == "new" for c in commands) == 1
