"""Verify GB1 acquisition order, common referencing and processed spectra."""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from nmr_tracks.experiments import GB1_ROOT, read_catalog, stable_lists
from nmr_tracks.spectrum import read_ft1


def _parameters(directory):
    """Read the scalar fields needed to compare the supplied Varian acquisitions."""
    text = (directory / "procpar").read_text(encoding="latin-1")
    keys = "time_run time_complete temp sfrq dfrq2 tof dof2 sw1 ni".split()
    result = {}
    for key in keys:
        match = re.search(rf"^{key} .*\n1 (\S+)", text, re.MULTILINE)
        if match is None:
            raise ValueError(f"{directory.name} lacks scalar {key}")
        value = match[1].strip('"')
        result[key] = (
            datetime.fromisoformat(value) if key.startswith("time") else float(value)
        )
    return result


def _transform_error(experiment, spectrum):
    (target,) = experiment.path.glob("[0-9]*.ft2")
    words = np.fromfile(target, dtype="<f4")
    reference = words[512:].reshape(-1, int(words[99]))
    if reference.shape[1] == 1024:
        reference = reference.T
    transformed = spectrum.conventional(first_point=experiment.first_point)
    return np.linalg.norm(transformed - reference) / np.linalg.norm(reference)


def audit(root=GB1_ROOT):
    """Check assumptions from acquisition records independently of any fit."""
    scans = read_catalog("gb1.csv", root)
    ordered = sorted(
        [(_parameters(exp.path), exp) for exp in scans],
        key=lambda item: item[0]["time_run"],
    )
    initial = ordered[0][0]
    previous = None
    for info, exp in ordered:
        if any(info[k] != initial[k] for k in ("sfrq", "dfrq2", "tof", "dof2")):
            raise ValueError(
                "GB1 transmitter settings changed. Check the carrier labels"
            )
        if info["temp"] != exp.hot or (previous and previous.hot != exp.start):
            raise ValueError(f"Check the catalog temperatures for {exp.name}")
        previous = exp
        scan = read_ft1(exp.path, h_range=(-6, 15))
        n, width = scan.signal.shape
        if n != info["ni"] or scan.n_sw != info["sw1"]:
            raise ValueError(f"Check the indirect timing for {exp.name}")
        other = exp.path.parent.parent / exp.path.name / "fid"
        same = None
        if other.is_file():
            same = (exp.path / "fid").read_bytes() == other.read_bytes()
        h, nitrogen = exp.carriers
        raw_h = scan.proton(width // 2)
        yield dict(
            experiment=exp.name,
            acquired=info["time_run"].isoformat(),
            seconds=(info["time_complete"] - info["time_run"]).total_seconds(),
            start_c=exp.start,
            target_c=exp.hot,
            pairs=n,
            columns=width,
            sw_n_hz=scan.n_sw,
            original_h_carrier=round(raw_h, 5),
            original_n_carrier=round(scan.n_carrier, 5),
            h_offset_ppm=round(h - raw_h, 5),
            n_offset_ppm=round(nitrogen - scan.n_carrier, 5),
            first_point=exp.first_point,
            relative_ft2_error=_transform_error(exp, scan),
            target_list_size=len(stable_lists(exp)[exp.hot]),
            same_raw_fid_in_parent=same,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=GB1_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/GB1/acquisitions.csv"))
    args = parser.parse_args()
    rows = list(audit(args.root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
