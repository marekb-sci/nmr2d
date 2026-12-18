"""Name saved predictions from one annotated starting peak list per scan."""

import argparse
import shutil
from pathlib import Path

from nmr_tracks.artifacts import locations, output_directory, read_scan, write_csv
from nmr_tracks.experiments import Experiment, stable_path
from nmr_tracks.pairing import pair


def run(raw, out, start_list=None):
    scans = locations(raw)
    if start_list and len(scans) > 1:
        raise ValueError("Use one scan directory with --start-list")
    if not start_list and scans == [Path(".")]:
        raise ValueError("Specify --start-list for a single acquisition")
    output_directory(out, raw)
    rows = []
    for path in scans:
        scan = read_scan(raw / path, "raw")
        source = start_list or stable_path(
            Experiment.from_metadata(scan.meta), scan.meta["start_c"]
        )
        paired = pair(scan, source)
        paired.save(out / path)
        magnitude = raw / path / "magnitude.npy"
        if magnitude.is_file():
            shutil.copyfile(magnitude, out / path / magnitude.name)
        rows.append(dict(paired.index_row(), named=paired.meta["named"]))
    if scans != [Path(".")]:
        write_csv(out / "scans.csv", rows)
    print(
        f"Paired {sum(r['named'] for r in rows)} of {sum(r['tracks'] for r in rows)} tracks in {out}"
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, help="raw scan or batch directory")
    cli.add_argument(
        "--start-list",
        type=Path,
        help="Sparky list (a batch uses its catalog locations)",
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="new directory for paired predictions"
    )
    args = cli.parse_args(argv)
    try:
        run(args.raw, args.out, args.start_list)
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
