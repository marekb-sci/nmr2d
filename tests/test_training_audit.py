"""Offline provenance checks for the fixed-width training comparisons."""

import json
from zipfile import ZipFile

import pytest

from benchmarks.robustness.jobs import record
from nmr_learning.colab import SNAPSHOT
from nmr_tracks.artifacts import digest


def legacy_job(folder, *, include_snapshot=False):
    folder.mkdir()
    report = dict(
        network="detector",
        simulation="legacy",
        trajectory="linear",
        amplitude="variable",
        width=64,
        train_seed=123,
        batch_size=32,
        steps=3,
        device="Tesla T4",
        features="full",
        seconds=0.1,
        validation=dict(step=2, f1=0.9),
        test=dict(f1=0.91),
    )
    (folder / "metrics.json").write_text(json.dumps(report))
    (folder / "history.csv").write_text("step\n1\n2\n3\n")
    (folder / "detector.npz").write_bytes(b"weights")
    (folder / "run.py").write_text("# launcher\n")
    with ZipFile(folder / "source.zip", "w") as archive:
        archive.writestr("worker.py", "# worker\n")
        if include_snapshot:
            archive.writestr(SNAPSHOT, b"")
    manifest = "".join(f"{digest(p)}  {p.name}\n" for p in folder.iterdir())
    (folder / "SHA256SUMS").write_text(manifest)


def test_legacy_record_checks_remote_worker_and_local_launcher(tmp_path):
    folder = tmp_path / "detector"
    legacy_job(folder)
    row = record(folder)
    assert row["legacy_per_batch"] == 32
    assert row["selected_step"] == 2
    assert row["launcher_sha256"] == digest(folder / "run.py")
    assert row["calibration_sha256"] == ""
    assert "--network detector --gpu T4 --simulation legacy" in row["arguments"]
    assert "--calibration" not in row["arguments"]
    (folder / "run.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="Unverified run.py"):
        record(folder)


def test_unexpected_calibration_cannot_be_logged_as_pure_legacy(tmp_path):
    folder = tmp_path / "detector"
    legacy_job(folder, include_snapshot=True)
    with pytest.raises(ValueError, match="Unexpected calibration"):
        record(folder)
