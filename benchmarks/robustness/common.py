"""Compare displacement errors on identical assignments across several fits."""

import argparse
from pathlib import Path

from benchmarks.robustness import report, run
from nmr_tracks.artifacts import output_directory, write_csv


def comparison(models, split):
    first = models[0]
    for model in models[1:]:
        if (
            model.targets != first.targets
            or model.sources != first.sources
            or model.pairs.keys() != first.pairs.keys()
        ):
            raise ValueError("The fits must use the same acquisitions and references")
    for target in ("endpoint", "intermediate"):
        groups = []
        for key in first.pairs:
            if key[0] == target:
                rows = [m.pairs[key] for m in models]
                if all(r["track"] for r in rows):
                    groups.append(rows)
        clean = [g for g in groups if not any(r["ambiguous"] for r in g)]
        for subset, selection in (("matched", groups), ("unflagged", clean)):
            for i, method in enumerate(models):
                for axis in ("h", "n"):
                    yield dict(
                        split=split,
                        target=target,
                        subset=subset,
                        method=method.method,
                        axis=axis,
                        assignments=len(selection),
                        **report.accuracy([s[i] for s in selection], axis),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--root", type=Path, default=run.DEFAULT)
    parser.add_argument("--split", action="append", choices=(*run.SPLITS, "both"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.methods)) < 2 or len(set(args.methods)) != len(args.methods):
        parser.error("Choose at least two distinct methods")
    rows = []
    for split in args.split or ["development"]:
        models = [
            report.read_method(args.root, m, split, signal=False) for m in args.methods
        ]
        rows.extend(comparison(models, split))
    output_directory(args.out)
    write_csv(args.out / "shifts.csv", rows)
    print(f"Compared {len(args.methods)} methods in {args.out}")


if __name__ == "__main__":
    main()
