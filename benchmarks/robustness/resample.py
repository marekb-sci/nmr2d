"""Paired sensitivity to sampling whole scans or simulated peak populations."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.robustness import report, run, score, simulate
from nmr_tracks.artifacts import output_directory, write_csv

SEED = 50827
DRAWS = 10000


def indices(groups, draws=DRAWS):
    """Keep row zero intact. Resample whole units within fixed groups."""
    rng = np.random.default_rng(SEED)
    values = np.asarray(groups)
    result = np.tile(np.arange(len(groups)), (draws + 1, 1))
    for group in np.unique(values):
        cols = np.flatnonzero(values == group)
        result[1:, cols] = rng.choice(cols, (draws, len(cols)))
    return result


def describe(metric, values, units):
    estimate = values[0]
    valid = values[1:][np.isfinite(values[1:])]
    low, high = np.percentile(valid, [2.5, 97.5])
    return dict(
        metric=metric,
        units=units,
        samples=len(valid),
        estimate=estimate,
        p025=low,
        p975=high,
    )


def divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full(a.shape, np.nan))


def shifts(reference, prediction):
    """Additive terms for shared-assignment mean absolute error and Pearson r."""
    x = np.asarray(reference, dtype=float)
    y = np.asarray(prediction, dtype=float)
    return [len(x), np.sum(abs(x - y)), x.sum(), y.sum(), x @ x, y @ y, x @ y]


def metrics(terms, samples):
    n, err, x, y, xx, yy, xy = np.asarray(terms)[samples].sum(axis=1).T
    scale = np.sqrt(np.maximum(0, n * xx - x * x) * np.maximum(0, n * yy - y * y))
    return np.stack((divide(err, n), divide(n * xy - x * y, scale)))


def paired_shifts(base, fit, names, samples):
    common = defaultdict(list)
    for key, a in base.pairs.items():
        b = fit.pairs[key]
        if key[0] == "endpoint" and a["track"] and b["track"]:
            common[key[1]].append((a, b))
    for axis in ("h", "n"):
        differences = []
        for side in (0, 1):
            terms = []
            for name in names:
                rows = common[name]
                x = [r[0][f"gt_{axis}_hz"] for r in rows]
                y = [r[side][f"predicted_{axis}_hz"] for r in rows]
                terms.append(shifts(x, y))
            differences.append(metrics(terms, samples))
        mae, correlation = differences[1] - differences[0]
        yield describe(f"{axis}_mae_change_hz", mae, len(names))
        yield describe(f"{axis}_r_change", correlation, len(names))


def measured(base, fit, *, draws=DRAWS):
    _, scans, signal = score.comparison(base, fit)
    for control in (False, True):
        effects = {
            r["experiment"]: r["difference_pp"]
            for r in signal
            if r["control"] == control
        }
        names = sorted(effects)
        samples = indices([s.split("/")[0] for s in names], draws)
        q = np.array([effects[k] for k in names])
        metric = "control_gain_pp" if control else "signal_gain_pp"
        yield describe(metric, np.median(q[samples], axis=1), len(names))
        gains = []
        for target in ("control",) if control else ("endpoint", "intermediate"):
            data = {
                r["experiment"]: (r["hits_after"] - r["hits_before"], r["eligible"])
                for r in scans
                if r["target"] == target
            }
            counts = np.asarray([data.get(k, (0, 0)) for k in names])
            net, eligible = counts[samples].sum(axis=1).T
            gain = divide(100 * net, eligible)
            yield describe(target + "_recall_gain_pp", gain, len(data))
            gains.append(gain)
        if not control:
            yield describe("recall_gain_pp", np.mean(gains, axis=0), len(names))
            yield from paired_shifts(base, fit, names, samples)


def simulated(before, after, *, draws=DRAWS):
    """Cluster repeated draws by protocol or the variants of one Voigt layout."""
    for summary in report.path_comparison(before, after):
        condition = summary["condition"]
        counts = defaultdict(lambda: np.zeros((2, 3)))
        for side, records in enumerate((before, after)):
            for r in records:
                if r["condition"] == condition:
                    unit = r["experiment"] if "experiment" in r else r["seed"]
                    counts[unit][side] += [
                        int(r[k]) for k in ("hits", "true", "predicted")
                    ]
        samples = indices([0] * len(counts), draws)
        totals = np.stack(list(counts.values()))[samples].sum(axis=1)
        hits, true, predicted = totals.transpose(2, 1, 0)
        results = {
            "f1": divide(2 * hits, true + predicted),
            "precision": divide(hits, predicted),
            "recall": divide(hits, true),
        }
        for metric, rates in results.items():
            change = 100 * (rates[1] - rates[0])
            metric += "_gain_pp"
            if not np.isclose(change[0], summary[metric]):
                raise ValueError(f"Inconsistent simulated {metric}")
            yield dict(condition=condition, **describe(metric, change, len(counts)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods", nargs="+")
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    cli.add_argument("--baseline", default="previous")
    cli.add_argument(
        "--study", action="append", choices=(*simulate.PROTOCOLS, "stress", "voigt")
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--draws", type=int, default=DRAWS)
    args = cli.parse_args()
    if args.draws < 1:
        cli.error("Choose a positive number of resamples")
    base = report.read_method(args.root, args.baseline, args.split)
    reference = {
        s: report.simulation_rows(args.root, s, base) for s in args.study or []
    }
    rows = []
    for method in args.methods:
        fit = report.read_method(args.root, method, args.split)
        key = dict(before=base.method, after=fit.method)
        for record in measured(base, fit, draws=args.draws):
            rows.append(dict(**key, study=args.split, condition="measured", **record))
        for study, ref in reference.items():
            current = report.simulation_rows(args.root, study, fit)
            for record in simulated(ref, current, draws=args.draws):
                rows.append(dict(**key, study=study, **record))
    output_directory(args.out)
    write_csv(args.out / "sensitivity.csv", rows)
    print(f"Compared {len(rows)} metrics in {args.out}")


if __name__ == "__main__":
    main()
