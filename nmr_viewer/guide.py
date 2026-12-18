"""Distribute the same results guide from the checkout and the portable file."""

from importlib.resources import files
from pathlib import Path


def write_guide(folder):
    """Keep an unrelated README safe when the caller uses an existing directory."""
    root = Path(__file__).resolve().parents[1]
    if root.is_dir():
        guide = root / "docs" / "handoff.md"
    else:
        guide = files("nmr_viewer").joinpath("README.md")
    contents = guide.read_bytes()
    path = folder / "README.md"
    if path.exists() and not path.read_bytes().startswith(contents.splitlines()[0]):
        path = folder / "HSQC-README.md"
    path.write_bytes(contents)
    return path.name
