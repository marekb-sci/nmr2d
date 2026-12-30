"""Run an isolated synthetic training job through the Colab CLI and fetch its results."""

import argparse
import fcntl
import hashlib
import json
import secrets
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

from . import FEATURE_SETS
from .calibration import load_calibration

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "__init__.py",
    "features.py",
    "calibration.py",
    "acquisition.py",
    "processing.py",
    "kernels.py",
    "stream.py",
    "network.py",
    "synthetic.py",
    "matching.py",
    "metrics.py",
    "train.py",
)
SNAPSHOT = "nmr_learning/calibrations/selected.toml"
TEMPORAL = ("sequence.py", "sequence_data.py", "windows.py", "train_sequence.py")


def prepare(folder, args):
    folder.mkdir(parents=True, exist_ok=True)
    package = folder / "source.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in args.sources:
            path = Path("nmr_learning") / name
            archive.write(ROOT / path, str(path))
        if args.snapshot is not None:
            archive.writestr(SNAPSHOT, args.snapshot.source)
            args.snapshot.archive(folder)

    arguments = [
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(args.seed),
        "--trajectory",
        args.trajectory,
        "--amplitude",
        args.amplitude,
        "--simulation",
        args.simulation,
        "--width",
        str(args.width),
        "--device",
        "cpu" if args.gpu == "cpu" else "cuda",
    ]
    if args.snapshot is not None:
        arguments.extend(["--calibration", SNAPSHOT])
    if args.legacy_fraction is not None:
        arguments.extend(["--legacy-fraction", str(args.legacy_fraction)])
    if args.network == "detector":
        arguments.extend(["--features", args.features])
    script = folder / "run.py"
    script.write_text(f"""import os
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path("/content/nmr")
with zipfile.ZipFile("/content/source.zip") as source:
    source.extractall(root)
command = [sys.executable, "-u", "-m", "nmr_learning.{args.module}", *{arguments!r}]
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as job:
    for line in job.stdout:
        print(line, end="", flush=True)
    if job.wait():
        raise RuntimeError("Training failed. See the preceding output.")
with zipfile.ZipFile("/content/results.zip", "w") as results:
    for name in {args.artifacts!r}:
        results.write(root / "output" / name, name)
print("Training complete", flush=True)
""")
    return package, script


def unpack(archive, folder, args):
    """Only import model arrays and reports. Never extract arbitrary archive paths."""
    with zipfile.ZipFile(archive) as results:
        if not set(args.artifacts).issubset(results.namelist()):
            raise ValueError("Incomplete Colab results")
        files = {name: results.read(name) for name in args.artifacts}
    metrics = json.loads(files["metrics.json"])
    expected = dict(
        network=args.network,
        trajectory=args.trajectory,
        amplitude=args.amplitude,
        simulation=args.simulation,
        width=args.width,
        steps=args.steps,
        batch_size=args.batch_size,
        train_seed=args.seed,
        validation_seed=args.seed + 1,
        test_seed=args.seed + 2,
        augmentation=args.augmentation,
    )
    if args.network == "detector":
        expected["features"] = args.features
    if args.snapshot is not None:
        if (folder / "calibration.toml").read_bytes() != args.snapshot.source:
            raise ValueError("The archived calibration changed during training")
        expected.update(args.provenance)
    if not all(files.values()) or not metrics.get("test"):
        raise ValueError("Incomplete Colab results")
    for field, value in expected.items():
        if metrics.get(field) != value:
            raise ValueError(f"Colab returned unexpected {field}, expected {value}")
    for name, content in files.items():
        (folder / name).write_bytes(content)
    return metrics["test"]


def run(args):
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another Colab job is already using {folder}") from exc
        if any((folder / f).exists() for f in args.artifacts):
            raise ValueError("Results already exist. Choose another --out directory.")
        package, script = prepare(folder, args)
        if args.prepare_only:
            print(f"Prepared {package} and {script}. No session was started.")
            return
        launch(args, package, script)


def launch(args, package, script):
    folder = package.parent
    session = f"nmr-{secrets.token_hex(4)}"
    private = ROOT / ".cache/colab"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    cli = ["colab", "--config", str(private / f"{session}.json")]
    hardware = [] if args.gpu == "cpu" else ["--gpu", args.gpu]
    stop = [*cli, "stop", "-s", session]
    print(
        f"Starting Colab {args.gpu} session {session}. Manual cleanup if interrupted",
        flush=True,
    )
    print(shlex.join(stop), flush=True)
    command = [*cli, "new", "-s", session, *hardware]
    subprocess.run(command, check=True)
    try:
        subprocess.run(
            [*cli, "upload", "-s", session, str(package), "/content/source.zip"],
            check=True,
        )
        execute = [*cli, "exec", "-s", session, "--timeout", "7200", "-f", str(script)]
        with (folder / "progress.log").open("w") as log:
            with subprocess.Popen(execute, stdout=subprocess.PIPE, text=True) as job:
                for line in job.stdout:
                    print(line, end="", flush=True)
                    print(line, end="", file=log, flush=True)
                if job.wait():
                    raise subprocess.CalledProcessError(job.returncode, execute)
        archive = folder / "results.zip"
        download = [
            *cli,
            "download",
            "-s",
            session,
            "/content/results.zip",
            str(archive),
        ]
        for attempt in range(3):
            try:
                subprocess.run(download, check=True)
                test = unpack(archive, folder, args)
                break
            except (subprocess.CalledProcessError, zipfile.BadZipFile):
                if attempt == 2:
                    raise
        checksums = []
        for path in (package, script, *(folder / name for name in args.artifacts)):
            checksums.append(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            )
        if args.snapshot is not None:
            checksums.append(f"{args.snapshot.sha256}  calibration.toml")
        (folder / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
        print(f"Synthetic test {json.dumps(test)}. Saved results to {folder}")
    finally:
        if subprocess.run(stop).returncode:
            print(
                "Colab cleanup failed. Please run",
                shlex.join(stop),
                file=sys.stderr,
            )
            raise RuntimeError("Unable to confirm that the Colab VM stopped")
        print(f"Stopped Colab session {session}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["T4", "L4", "A100", "cpu"], default="T4")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--width", type=int, default=64, help="hidden channels per layer"
    )
    parser.add_argument(
        "--features", choices=FEATURE_SETS, help="detector input projections"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--network",
        choices=("detector", "temporal"),
        default="detector",
        help="train the endpoint detector or the temporal correction network",
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="package code without starting a VM"
    )
    parser.add_argument(
        "--trajectory",
        choices=("linear", "curved"),
        help="physical path geometry (default linear for detector, curved for temporal)",
    )
    parser.add_argument(
        "--amplitude",
        choices=("constant", "intrinsic", "variable"),
        default="variable",
        help="apparent peak height across increments (default variable)",
    )
    parser.add_argument(
        "--simulation",
        choices=("calibrated", "legacy"),
        default="calibrated",
        help="whole acquisitions (default) or the historical stress generator",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="complete TOML snapshot for calibrated training",
    )
    parser.add_argument(
        "--legacy-fraction",
        type=float,
        help="share of each calibrated training batch drawn from the legacy generator",
    )
    args = parser.parse_args(argv)
    if args.simulation == "legacy" and args.calibration is not None:
        parser.error("--calibration requires --simulation calibrated")
    if args.simulation == "legacy" and args.amplitude == "intrinsic":
        parser.error("--amplitude intrinsic requires --simulation calibrated")
    temporal = args.network == "temporal"
    if temporal and args.features is not None:
        parser.error("--features applies to the detector only")
    if not temporal:
        args.features = args.features or "full"
    args.trajectory = args.trajectory or ("curved" if temporal else "linear")
    args.module = "train_sequence" if temporal else "train"
    args.sources = SOURCES + TEMPORAL if temporal else SOURCES
    weights = "trajectory.npz" if temporal else "detector.npz"
    args.artifacts = (weights, "history.csv", "metrics.json")
    name = f"{args.network}-{args.trajectory}-{args.amplitude}"
    if args.simulation != "calibrated":
        name += f"-{args.simulation}"
    if args.legacy_fraction is not None:
        name += f"-mix{args.legacy_fraction}"
    if args.width != 64:
        name += f"-w{args.width}"
    if not temporal and args.features != "full":
        name += f"-{args.features}"
    args.out = args.out or ROOT / "runs" / name
    if args.batch_size is None:
        args.batch_size = 96 if temporal else 32
    if args.seed is None:
        args.seed = 29451 if temporal else 15021
    if min(args.steps, args.batch_size, args.width) < 1:
        parser.error("Steps, batch size and width must be positive")
    args.augmentation = None
    if args.legacy_fraction is not None:
        from .mixtures import settings

        try:
            args.augmentation = settings(
                args.legacy_fraction, args.batch_size, args.simulation, args.amplitude
            )
        except ValueError as exc:
            parser.error(str(exc))
        args.sources += ("mixtures.py",)
    try:
        args.snapshot = None
        if args.simulation == "calibrated":
            args.snapshot = load_calibration(args.calibration)
            # Convert tuple-valued policy entries to their JSON array representation.
            args.provenance = json.loads(
                json.dumps(args.snapshot.metadata(args.network))
            )
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
