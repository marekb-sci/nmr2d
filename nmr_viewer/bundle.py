"""Pack the CPU predictor and two selected checkpoints into a Python zipapp."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "dist" / "predict.pyz"
# On Linux this also makes the app executable on a machine with just uv.
LAUNCHER = (
    "#!/usr/bin/env -S uv run --no-project --python 3.12 "
    "--with numpy,scipy,matplotlib,torch==2.14.1 --index https://download.pytorch.org/whl/cpu python\n"
)


def sources(weights=None, trajectory_weights=None):
    """Only distribute the inference code, viewer template and numeric weights."""
    yield "nmr_viewer/handoff.py", "__main__.py"
    modules = {
        "nmr_tracks": (
            "__init__ artifacts curves detection estimator experiments fit "
            "neural pairing prediction profiles reconstruct references scoring spectrum "
            "temperature validation"
        ),
        "nmr_viewer": "__init__ guide keypoint_plots keypoints quicklook shift_plots shifts viewer",
        "nmr_learning": "__init__ features network sequence",
    }
    for package, names in modules.items():
        for module in names.split():
            name = f"{package}/{module}.py"
            yield name, name
    for ext in ("html", "css", "js"):
        asset = f"nmr_viewer/viewer.{ext}"
        yield asset, asset
    yield "nmr_tracks/gb1.sha256", "nmr_tracks/gb1.sha256"
    yield "docs/handoff.md", "nmr_viewer/README.md"
    yield weights or "learning/detector.npz", "nmr_learning/detector.npz"
    yield (
        trajectory_weights or "learning/temporal/trajectory.npz",
        "nmr_learning/trajectory.npz",
    )


def build(path=PROGRAM, *, weights=None, trajectory_weights=None):
    # Check every input before opening an existing app for writing.
    contents = []
    output = path.resolve()
    for source, target in sources(weights, trajectory_weights):
        source = ROOT / source
        if source.resolve() == output:
            raise ValueError("Choose an output path separate from the input files")
        contents.append((target, source.read_bytes()))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(LAUNCHER.encode("ascii"))
        with ZipFile(stream, "w") as archive:
            for target, content in contents:
                # Fixed timestamps make repeated builds byte-identical.
                archive.writestr(ZipInfo(target), content, ZIP_DEFLATED)
    path.chmod(0o755)
    return path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=PROGRAM)
    cli.add_argument("--weights", type=Path, help="detector checkpoint")
    cli.add_argument("--trajectory-weights", type=Path, help="temporal checkpoint")
    args = cli.parse_args(argv)
    try:
        app = build(
            args.out,
            weights=args.weights.resolve() if args.weights else None,
            trajectory_weights=args.trajectory_weights.resolve()
            if args.trajectory_weights
            else None,
        )
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Built {app}")


if __name__ == "__main__":
    main()
