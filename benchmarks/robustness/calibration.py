"""Recreate the numerical gap treatments without altering the bundled snapshot."""

import argparse
from dataclasses import replace
from pathlib import Path

from nmr_learning.calibration import load_calibration, parse_calibration

GAP_PROBABILITY = {"gap33": 1 / 3, "gap67": 2 / 3, "scatter25": 0.25}


def treatment(name):
    """The scatter-only arm replaces the contiguous block with more random gaps."""
    original = load_calibration()
    probability = GAP_PROBABILITY[name]
    identifier = f"{original.id}-{name}"
    gaps = original.gaps
    text = original.source.decode()
    text = text.replace('id = "hsqc-v1"', f'id = "{identifier}"')
    text = text.replace("gap_probability = 0.10", f"gap_probability = {probability}")
    if name == "scatter25":
        gaps = replace(gaps, block_fraction=0.0, scatter_fraction=0.20)
        text = text.replace("block_fraction = 0.0625", "block_fraction = 0.0")
        text = text.replace("scatter_fraction = 0.1", "scatter_fraction = 0.2")
    result = parse_calibration(text.encode())
    expected = replace(
        original,
        id=identifier,
        gaps=gaps,
        training=replace(original.training, gap_probability=probability),
        source=result.source,
    )
    if result != expected:
        raise ValueError(f"Unintended changes in {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/improvement/calibrations")
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in GAP_PROBABILITY:
        snapshot = treatment(name)
        path = args.out / f"{name}.toml"
        if path.exists():
            if path.read_bytes() != snapshot.source:
                raise ValueError(f"Different snapshot at {path}")
        else:
            path.write_bytes(snapshot.source)
        print(path, snapshot.sha256)


if __name__ == "__main__":
    main()
