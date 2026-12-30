"""Recreate numerical training variants without altering the bundled snapshot."""

import argparse
import json
import tomllib
from pathlib import Path

from nmr_learning.calibration import load_calibration, parse_calibration

GAP_PROBABILITY = {"gap33": 1 / 3, "gap67": 2 / 3, "scatter25": 0.25, "block25": 0.25}
VARIANTS = {
    "pdz-weight": {
        "training.weights_64": [1.0, 2.0, 1.0],
        "training.weights_128": [1.0, 2.0],
    },
    "intensity": {
        "height.brightness_sd": 0.32,
        "height.scan_sd": 0.20,
        "height.growth_probability": 0.10,
        "height.dip_probability": 0.10,
    },
    "curvature": {
        "protein.GB3.bend_scale": [5.1, 27.0],
        "protein.PDZ.bend_scale": [4.5, 21.0],
        "protein.GB1.bend_scale": [4.05, 46.5],
    },
}


def treatment(name):
    """Write all variants from the same reference. Check every key afterwards."""
    base = load_calibration()
    gap = "gap33" if name in VARIANTS else name
    suffix = f"gap33-{name}" if name in VARIANTS else name
    changes = {
        "id": f"{base.id}-{suffix}",
        "training.gap_probability": GAP_PROBABILITY[gap],
        **VARIANTS.get(name, {}),
    }
    if name == "scatter25":
        changes.update({"gaps.block_fraction": 0.0, "gaps.scatter_fraction": 0.2})
    elif name == "block25":
        changes.update({"gaps.block_fraction": 0.2, "gaps.scatter_fraction": 0.0})
    text = base.source.decode()
    expected = tomllib.loads(text)
    for path, value in changes.items():
        section = expected
        *parents, field = path.split(".")
        for parent in parents:
            section = section[parent]
        if field not in section:
            raise ValueError(f"Unknown calibration key {path}")
        section[field] = value
    header = ""
    lines = []
    for line in text.splitlines():
        if line.startswith("["):
            header = line[1:-1] + "."
        if " = " in line and not line.startswith("#"):
            key = line.split(" = ", 1)[0]
            if header + key in changes:
                line = key + " = " + json.dumps(changes[header + key])
        lines.append(line)
    updated = "\n".join(lines) + "\n"
    if tomllib.loads(updated) != expected:
        raise ValueError(f"Unintended changes in {name}")
    return parse_calibration(updated.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/improvement/calibrations")
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in (*GAP_PROBABILITY, *VARIANTS):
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
