"""Pack the CPU predictor and both sets of weights into one Python zipapp."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "dist" / "predict.pyz"
# On Linux this also makes the app executable on a machine with just uv.
LAUNCHER = (
    "#!/usr/bin/env -S uv run --no-project --python 3.12 "
    "--with numpy,scipy,matplotlib,torch==2.14.1 --index https://download.pytorch.org/whl/cpu python\n"
)


def sources():
    """Only distribute the inference code, viewer template and numeric weights."""
    yield "predict.py", "__main__.py"
    modules = (
        "__init__ curves detection estimator evaluation experiments fit guide "
        "keypoint_plots keypoints neural quicklook reconstruct references "
        "shift_plots shifts spectrum tables temperature validation viewer"
    )
    for module in modules.split():
        name = f"nmr_tracks/{module}.py"
        yield name, name
    yield "nmr_tracks/viewer.html", "nmr_tracks/viewer.html"
    yield "nmr_tracks/gb1.sha256", "nmr_tracks/gb1.sha256"
    yield "docs/README.md", "nmr_tracks/README.md"
    for module in ("__init__", "network", "sequence"):
        name = f"nmr_learning/{module}.py"
        yield name, name
    yield "learning/detector.npz", "nmr_learning/detector.npz"
    yield "learning/temporal/trajectory.npz", "nmr_learning/trajectory.npz"


def build(path=PROGRAM):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(LAUNCHER.encode("ascii"))
        with ZipFile(stream, "w") as archive:
            for source, target in sources():
                # Fixed timestamps make repeated builds byte-identical.
                archive.writestr(
                    ZipInfo(target), (ROOT / source).read_bytes(), ZIP_DEFLATED
                )
    path.chmod(0o755)
    return path


if __name__ == "__main__":
    print(f"Built {build()}")
