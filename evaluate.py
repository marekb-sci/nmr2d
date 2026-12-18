"""Compare frozen peak assignments with later ground-truth (GT) peak lists."""

import argparse
from pathlib import Path

from nmr_tracks.artifacts import locations, output_directory, read_scan, write_csv
from nmr_tracks.scoring import DETAILS, catalog_targets, evaluate, groups


def run(paired, out, gt=None, fraction=None, increment=None):
    scans = locations(paired)
    if not gt and scans == [Path(".")]:
        raise ValueError("Specify --gt for a single acquisition")
    if gt and len(scans) > 1:
        raise ValueError("Use one scan directory with --gt")
    if not gt and (fraction is not None or increment is not None):
        raise ValueError("--fraction and --increment require --gt")
    results = []
    for path in scans:
        scan = read_scan(paired / path, "paired")
        if gt:
            f = 1.0 if fraction is None else fraction
            results.append(evaluate(scan, gt, f, increment=increment))
        else:
            for target, f, temp in catalog_targets(scan):
                results.append(evaluate(scan, target, f, temp))
    output_directory(out, paired)
    write_csv(
        out / "comparisons.csv", (r for _, rows in results for r in rows), DETAILS
    )
    write_csv(out / "summary.csv", [summary for summary, _ in results])
    pooled = list(groups(results))
    write_csv(out / "groups.csv", pooled)
    for row in pooled:
        if row["group"] == "all":
            print(
                f"{row['target']} · {row['within']} / {row['eligible']} within tolerance"
            )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired", type=Path, help="paired scan or batch directory")
    cli.add_argument(
        "--gt", type=Path, help="Sparky target list (batch defaults to catalog lists)"
    )
    location = cli.add_mutually_exclusive_group()
    location.add_argument(
        "--fraction", type=float, help="heating fraction in [0,1] (default 1)"
    )
    location.add_argument(
        "--increment", type=int, help="exact acquisition index, including cooling"
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="new directory for evaluation tables"
    )
    args = cli.parse_args(argv)
    try:
        run(args.paired, args.out, args.gt, args.fraction, args.increment)
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
