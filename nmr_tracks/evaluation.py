"""Summarize endpoint and intermediate checks directly from exported tables."""

import csv
import gzip
from collections import defaultdict
from itertools import groupby

import numpy as np


def records(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _changes(pairs):
    """Remove scan-wide motion separately from predictions and references."""
    reference = np.array(
        [
            [
                float(r["ref_h"]) - float(r["ref_h_start"]),
                float(r["ref_n"]) - float(r["ref_n_start"]),
            ]
            for r in pairs
        ]
    )
    fitted = reference + np.array(
        [[float(r["err_change_h"]), float(r["err_change_n"])] for r in pairs]
    )
    changes = np.column_stack((reference, fitted))
    return changes - np.median(changes, axis=0)


def comparisons(folder):
    """Group matched warm displacements by experiment, retaining both nuclei."""
    summary = {r["experiment"]: r for r in records(folder, "summary")}
    warm, interior = defaultdict(list), defaultdict(list)
    for row in records(folder, "validation"):
        if row["status"] not in ("within", "outside_tolerance", "unmatched"):
            continue
        name = row["experiment"]
        group = (
            warm
            if float(row["target_c"]) == float(summary[name]["hot_c"])
            else interior
        )
        group[name].append(row)

    for name, run in summary.items():
        matches = [r for r in warm[name] if r["status"] != "unmatched"]
        changes = _changes(matches) if matches else np.empty((0, 4))
        yield run, matches, interior[name], changes


def _aggregate(label, group):
    runs = [r for r, *_ in group]
    matches = [r for _, rows, _, _ in group for r in rows]
    middle = [r for _, _, rows, _ in group for r in rows]
    centered = np.vstack([v for _, _, _, v in group])

    def total(key):
        return sum(int(run[key]) for run in runs)

    def median(key):
        if matches:
            return np.median([abs(float(r[key])) for r in matches])

    def mean(key):
        if all(r[key] for r in runs):
            return np.mean([float(r[key]) for r in runs])

    def correlation(a, b):
        if len(centered) > 1 and np.std(centered[:, a]) and np.std(centered[:, b]):
            return np.corrcoef(centered[:, a], centered[:, b])[0, 1]

    return dict(
        group=label,
        scans=len(runs),
        tracks=total("tracks"),
        named=total("named"),
        eligible=total("eligible"),
        assigned=len(matches),
        within=total("within"),
        median_abs_h_hot=median("err_h"),
        median_abs_n_hot=median("err_n"),
        median_abs_delta_h=median("err_change_h"),
        median_abs_delta_n=median("err_change_n"),
        centered_delta_h_r=correlation(0, 2),
        centered_delta_n_r=correlation(1, 3),
        intermediate_eligible=len(middle),
        intermediate_assigned=sum(r["status"] != "unmatched" for r in middle),
        intermediate_within=sum(r["status"] == "within" for r in middle),
        mean_moving_score=mean("moving_score"),
        mean_h_only_score=mean("h_only_score"),
        mean_stationary_score=mean("stationary_score"),
    )


def write_groups(folder):
    """Pool assignment errors over pairs and average signal scores over scans."""
    data = list(comparisons(folder))
    transient = [item for item in data if item[0]["control"] == "False"]
    groups = {"changing": transient}
    for key in ["protein", "profile"]:
        for record in transient:
            groups.setdefault(record[0][key], []).append(record)
    groups["stable"] = [item for item in data if item[0]["control"] == "True"]
    rows = [_aggregate(label, group) for label, group in groups.items() if group]
    with (folder / "groups.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def write_repeatability(folder):
    """Compare separately fitted changes over the same nominal temperature span."""
    runs = {
        r["experiment"]: r
        for r in records(folder, "summary")
        if r["control"] == "False"
    }

    def interval(run):
        return run["protein"], float(run["start_c"]), float(run["hot_c"])

    scans = defaultdict(int)
    for run in runs.values():
        scans[interval(run)] += 1
    repeated = defaultdict(list)
    for peak in records(folder, "peaks"):
        run = runs.get(peak["experiment"])
        if run and peak["assignment"]:
            repeated[interval(run), peak["assignment"]].append(peak)

    fields = [
        "protein",
        "start_c",
        "hot_c",
        "assignment",
        "scans",
        "matched",
        "unflagged",
        "median_delta_h",
        "median_delta_n",
        "mad_delta_h",
        "mad_delta_n",
        "range_delta_h",
        "range_delta_n",
    ]
    with (folder / "repeatability.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for (span, name), peaks in sorted(repeated.items()):
            if len(peaks) < 2:
                continue
            change = np.array(
                [[float(r["delta_h"]), float(r["delta_n"])] for r in peaks]
            )
            center = np.median(change, axis=0)
            mad = np.median(abs(change - center), axis=0)
            spread = np.ptp(change, axis=0)
            writer.writerow(
                [
                    *span,
                    name,
                    scans[span],
                    len(peaks),
                    sum(not r["flags"] for r in peaks),
                    *np.round([*center, *mad, *spread], 8),
                ]
            )


def _curve_check(run, peaks, traces, references):
    """Measure departures from the chord and stability across a full control."""
    heights = []
    departures = []
    folds = []
    stable = run["control"] == "True"
    hits = 0
    for key, peak in peaks.items():
        if not peak["assignment"] or key not in traces:
            continue
        trace = traces[key]
        if stable and key in references:
            errors = np.abs(trace[:, :2] - references[key])
            hits += int(np.all(errors <= [0.020, 0.150]))
        if peak["flags"]:
            continue
        departures.append(
            [float(peak["departure_rms_h"]), float(peak["departure_rms_n"])]
        )
        a = trace[:, 2]
        edge = max(1, round(0.1 * len(a)))
        first = np.median(a[:edge])
        if first > 0:
            heights.append(np.median(a[-edge:]) / first)
        if np.isfinite(trace[:, 3:]).all() and a.mean() > 0:
            rms = np.sqrt(np.mean(trace[:, 3:] ** 2, axis=0))
            rms[2] /= a.mean()
            folds.append(rms)

    dh, dn = np.median(departures, axis=0) if departures else (None, None)
    fh, fn, fa = np.median(folds, axis=0) if folds else (None, None, None)
    return dict(
        experiment=run["experiment"],
        control=stable,
        named_unflagged=len(departures),
        median_departure_rms_h=dh,
        median_departure_rms_n=dn,
        height_ratios=len(heights),
        median_end_start_height_ratio=np.median(heights) if heights else None,
        matched_in_folds=len(folds),
        median_fold_rms_h=fh,
        median_fold_rms_n=fn,
        median_fold_rms_relative_height=fa,
        control_eligible=run["eligible"] if stable else None,
        control_within_all_increments=hits if stable else None,
    )


def write_curve_checks(folder):
    """Check all measured and interpolated positions in each stable control."""
    runs = {r["experiment"]: r for r in records(folder, "summary")}
    if not any(r.get("flexible") == "True" for r in runs.values()):
        return
    references = defaultdict(dict)
    peaks = defaultdict(dict)
    traces = defaultdict(dict)
    for row in records(folder, "validation"):
        if row["status"] in ("within", "outside_tolerance"):
            references[row["experiment"]][row["track"]] = (
                float(row["ref_h"]),
                float(row["ref_n"]),
            )
    for row in records(folder, "peaks"):
        peaks[row["experiment"]][row["track"]] = row
    fields = (
        "h_ppm",
        "n_ppm",
        "height_noise_units",
        "fold_rms_h_ppm",
        "fold_rms_n_ppm",
        "fold_rms_height",
    )
    with gzip.open(folder / "trajectories.csv.gz", "rt") as stream:
        reader = csv.DictReader(stream)
        for (name, track), points in groupby(
            reader, lambda r: (r["experiment"], r["track"])
        ):
            traces[name][track] = np.array(
                [[float(q[k]) if q[k] else np.nan for k in fields] for q in points]
            )
    rows = [
        _curve_check(run, peaks[name], traces[name], references[name])
        for name, run in runs.items()
    ]
    with (folder / "curve_checks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation(folder):
    write_groups(folder)
    write_repeatability(folder)
    write_curve_checks(folder)
