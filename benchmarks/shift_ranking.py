"""Check how well a starting list identifies the largest shifts in each scan."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from nmr_tracks.artifacts import output_directory, read_csv, write_csv
from nmr_viewer.galleries import endpoint_rows


def ranking(annotations, shifts, references, mhz, limit):
    """Use the predicted ordering as exported, before consulting any targets."""
    assigned = {
        a["assignment"]: int(a["track"]) for a in annotations if a["status"] == "paired"
    }
    names = [s["assignment"] for s in shifts]
    values = np.array([float(s["shift_hz"]) for s in shifts])
    if (
        len(names) != len(assigned)
        or {s["assignment"]: int(s["track"]) for s in shifts} != assigned
        or not np.isfinite(values).all()
        or np.any(np.diff(values) > 0)
    ):
        raise ValueError("Ranked shifts disagree with the starting assignments")
    predicted = dict(zip(names, values, strict=True))
    first = set(names[:limit])

    reference = {}
    for r in references:
        if r["status"] not in ("within", "outside_tolerance", "unmatched"):
            continue
        label = r["assignment"]
        h = float(r["ref_h"]) - float(r["ref_h_start"])
        n = float(r["ref_n"]) - float(r["ref_n_start"])
        reference[label] = np.hypot(h * mhz[0], n * mhz[1])
        if r["track"]:
            length = np.hypot(float(r["predicted_h_hz"]), float(r["predicted_n_hz"]))
            if not np.isclose(predicted[label], length, rtol=1e-10, atol=1e-10):
                raise ValueError(f"Different fitted displacement for {label}")

    shared = [name for name in names if name in reference]
    actual = [reference[name] for name in shared]
    fitted = [predicted[name] for name in shared]
    correlation = None
    if len(shared) > 1 and np.ptp(actual) > 0 and np.ptp(fitted) > 0:
        correlation = float(spearmanr(actual, fitted).statistic)

    # Reference peaks missed at the start still occupy places in the top list.
    order = sorted(reference, key=lambda name: (-reference[name], name))
    largest = set(order[:limit])
    return dict(
        top_k=limit,
        eligible=len(reference),
        compared=len(shared),
        spearman_r=correlation,
        reference_top=len(largest),
        predicted_top=len(first),
        top_overlap=len(largest & first),
        top_missed_at_start=len(largest - assigned.keys()),
        top_without_target=len(first - reference.keys()),
    )


def study(paired, evaluation, limit=10):
    if limit < 1:
        raise ValueError("Choose a positive --top")
    for scan, _, references in endpoint_rows(paired, evaluation):
        m = scan.meta
        if m["control"]:
            continue  # Every reference shift is zero.
        folder = (
            paired if (paired / "metadata.json").is_file() else paired / m["experiment"]
        )
        shifts = read_csv(folder / "shifts.csv")
        stats = ranking(
            scan.annotations, shifts, references, (m["h_mhz"], m["n_mhz"]), limit
        )
        flagged = [r for r in references if r["ambiguous"] == "True"]
        yield dict(
            experiment=m["experiment"],
            listed=sum(a["status"] != "outside_window" for a in scan.annotations),
            named=m["named"],
            ambiguous=sum(a["ambiguous"] == "True" for a in scan.annotations),
            ambiguous_compared=sum(
                r["status"] in ("within", "outside_tolerance") for r in flagged
            ),
            ambiguous_within=sum(r["status"] == "within" for r in flagged),
            within=sum(r["status"] == "within" for r in references),
            **stats,
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired", type=Path)
    cli.add_argument(
        "evaluation", type=Path, help="endpoint evaluation of the same scans"
    )
    cli.add_argument(
        "--top", type=int, default=10, help="number of largest shifts to compare"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        rows = list(study(args.paired, args.evaluation, args.top))
        if not rows:
            raise ValueError("No changing-temperature acquisitions to rank")
        output_directory(args.out, args.paired)
        write_csv(args.out / "rankings.csv", rows)
        shared = sum(r["top_overlap"] for r in rows)
        total = sum(r["reference_top"] for r in rows)
        print(
            f"Recovered {shared} of {total} top-{args.top} labels across {len(rows)} scans"
        )
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
