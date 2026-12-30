"""Build the offline comparison chart directly from the published CSV tables."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.generate import catalog
from nmr_tracks.artifacts import read_csv

ROOT = Path("docs/results/improvement")
BASE = "previous"
LABELS = {
    "balanced46-d:score30": "Detector average + revised fit",
    "previous46-h:score30": "Original + revised fit",
    "balance-d": "Detector average",
    "v1": "Calibrated pair",
    "recreated-fit:score30": "Rebuilt average + revised fit",
    "pdz46-d:score30": "PDZ weighting + revised fit",
    "mix50-d": "Mixed training",
    "balanced46-d:score40": "Candidate at cutoff 0.40",
}
CONDITIONS = {
    "complete": "Calibrated · complete",
    "gaps": "Calibrated · simulated gaps",
    "fold": "Calibrated · interleaved fifth",
    "curved-constant": "Voigt · curved · constant height",
    "curved-variable": "Voigt · curved · variable height",
    "linear-constant": "Voigt · linear · constant height",
    "linear-variable": "Voigt · linear · variable height",
}


def scan_names():
    for exp, p in catalog():
        if exp.control:
            yield exp.name, f"{p.protein} · {p.start_c:g} °C · {p.pairs} pairs"
        else:
            profile = "slow ramp" if p.slow else p.profile
            temperature = f"{p.start_c:g} → {p.hot_c:g} °C"
            yield exp.name, f"{p.protein} · {temperature} · {profile} · {p.pairs} pairs"


def pair(row, pattern, count):
    a, b = [float(row[pattern.format(side)]) for side in ("before", "after")]
    return [int(row[count]), a, b, b - a]


def measured(folder):
    """Use the published shared-assignment statistics for each model pair."""
    result = {}
    names = dict(scan_names())
    for table in ("positions", "scans"):
        for r in read_csv(folder / f"{table}.csv"):
            method = r["after"]
            if method == BASE:
                continue
            target = r["target"]
            scan = (
                names[r["experiment"]] if table == "scans" else "All applicable scans"
            )
            rows = {target: pair(r, "hits_{}", "eligible")}
            if target == "endpoint":
                for axis in ("h", "n"):
                    for metric, field in (("mae", "mae_{}_hz"), ("r", "pearson_r_{}")):
                        rows[f"{axis}_{metric}"] = pair(
                            r, f"{axis}_{field}", "assigned_both"
                        )
            for key, values in rows.items():
                result.setdefault(key, {}).setdefault(scan, {})[method] = values

    signal = read_csv(folder / "signal.csv")
    for key, flag in (("q", "False"), ("stable", "True")):
        overall = {}
        result[key] = {"All applicable scans": overall}
        for method in LABELS:
            rows = [r for r in signal if r["after"] == method and r["control"] == flag]
            for r in rows:
                scan = names[r["experiment"]]
                result[key].setdefault(scan, {})[method] = [
                    1,
                    100 * float(r["previous"]),
                    100 * float(r["current"]),
                    float(r["difference_pp"]),
                ]
            overall[method] = [
                len(rows),
                100 * median(float(r["previous"]) for r in rows),
                100 * median(float(r["current"]) for r in rows),
                median(float(r["difference_pp"]) for r in rows),
            ]
    return result


def simulated(folder):
    cases = read_csv(folder / "synthetic.csv")
    result = {}
    for key in ("f1", "precision", "recall", "joint_recall"):
        result[key] = {}
        for condition, label in CONDITIONS.items():
            rows = {r["after"]: r for r in cases if r["condition"] == condition}
            base = 100 * float(rows[BASE][key])
            counts = {}
            for method in LABELS:
                value = 100 * float(rows[method][key])
                counts[method] = [int(rows[method]["scans"]), base, value, value - base]
            result[key][label] = counts
    return result


def render(panels):
    data = {}
    for panel, metrics in panels.items():
        data[panel] = {
            key: {case: [rows[m] for m in LABELS] for case, rows in groups.items()}
            for key, groups in metrics.items()
        }
    payload = json.dumps(
        dict(labels=LABELS, data=data),
        allow_nan=False,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("<!--TABLES-->", payload.replace("<", r"\u003c"))


def build(root):
    panels = {key: measured(root / key) for key in ("check", "development", "both")}
    panels["simulated"] = simulated(root / "check")
    return render(panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "comparison.html")
    args = parser.parse_args()
    args.out.write_text(build(args.root), encoding="utf-8")


if __name__ == "__main__":
    main()
