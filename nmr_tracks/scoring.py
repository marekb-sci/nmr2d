"""Score frozen start assignments against independent, possibly incomplete lists."""

from collections import Counter, defaultdict

import numpy as np

from .artifacts import digest
from .experiments import Experiment, stable_paths
from .pairing import read_list
from .references import position_errors, reference_pairs, within_tolerance

DETAILS = """
experiment target target_c fraction increment assignment track status ambiguous
ref_h_start ref_n_start ref_h ref_n predicted_h predicted_n err_start_h err_start_n
err_h err_n err_change_h err_change_n gt_h_hz predicted_h_hz gt_n_hz predicted_n_hz
unchanged_hit common_hit
""".split()


def catalog_targets(scan):
    """Score each available heating temperature once. Keep controls separate."""
    exp = Experiment.from_metadata(scan.meta)
    lists = stable_paths(exp)
    if exp.hot not in lists:
        raise ValueError(f"Missing endpoint list for {exp.name} at {exp.hot:g} °C")
    for temp, path in sorted(lists.items()):
        if temp != exp.start or exp.control:
            fraction = (
                1.0 if exp.control else (temp - exp.start) / (exp.hot - exp.start)
            )
            yield path, fraction, temp


def compare_positions(scan, targets, predictions):
    """Join by label and saved track ID only. No target affects correspondence."""
    starts = {
        r["assignment"]: (float(r["h_ppm"]), float(r["n_ppm"]))
        for r in scan.annotations
    }
    annotations = {r["assignment"]: r for r in scan.annotations}
    index = {p["track"]: i for i, p in enumerate(scan.tracks)}
    initial = scan.positions(0)
    shifts = predictions - initial
    common = np.median(shifts, axis=0) if len(shifts) else None

    for row in reference_pairs(scan, starts, targets):
        name = row["assignment"]
        annotation = annotations.get(name)
        if annotation and annotation["track"]:
            row["track"] = int(annotation["track"])
            row["ambiguous"] = annotation["ambiguous"] in (True, "True")
        if row["status"] == "unmatched":
            change = np.subtract(targets[name], starts[name])
            row["unchanged_hit"] = within_tolerance(change)
            row["common_hit"] = common is not None and within_tolerance(change - common)
            if row["track"] is not None:
                i = index[row["track"]]
                row.update(
                    position_errors(
                        initial[i], predictions[i], starts[name], targets[name]
                    )
                )
                for k, axis in enumerate(("h", "n")):
                    mhz = scan.meta[f"{axis}_mhz"]
                    row[f"gt_{axis}_hz"] = change[k] * mhz
                    row[f"predicted_{axis}_hz"] = shifts[i, k] * mhz
        yield row


def statistics(reference, predicted):
    """Use every assigned pair. Pearson's r needs variation on both axes."""
    if not len(reference):
        return None, None
    mae = float(np.mean(abs(predicted - reference)))
    if len(reference) < 2 or np.ptp(reference) == 0 or np.ptp(predicted) == 0:
        return mae, None
    return mae, float(np.corrcoef(reference, predicted)[0, 1])


def metrics(rows):
    """Count misses in the hit rate and compute continuous errors on pairs only."""
    counts = Counter(r["status"] for r in rows)
    matched = [r for r in rows if r["status"] in ("within", "outside_tolerance")]
    eligible = len(matched) + counts["unmatched"]
    within = counts["within"]
    values = dict(
        eligible=eligible,
        assigned=len(matched),
        within=within,
        rate=within / eligible if eligible else None,
        unmatched=counts["unmatched"],
        outside_tolerance=counts["outside_tolerance"],
        missing_start=counts["missing_start"],
        missing_target=counts["missing_target"],
        outside_window=counts["outside_window"],
        ambiguous=sum(r["ambiguous"] for r in matched),
        unchanged_within=sum(r.get("unchanged_hit", False) for r in rows),
        common_within=sum(r.get("common_hit", False) for r in rows),
    )
    for axis in ("h", "n"):
        target = np.array([r[f"gt_{axis}_hz"] for r in matched])
        prediction = np.array([r[f"predicted_{axis}_hz"] for r in matched])
        mae, correlation = statistics(target, prediction)
        values[f"{axis}_mae_hz"] = mae
        values[f"{axis}_pearson_r"] = correlation
        for field in (axis, "change_" + axis):
            errors = [abs(r[f"err_{field}"]) for r in matched]
            values[f"median_abs_{field}_ppm"] = np.median(errors) if errors else None
    return values


def evaluate(scan, gt, fraction=1.0, target_c=None, increment=None):
    if scan.meta["stage"] != "paired":
        raise ValueError("Evaluation requires paired predictions")
    m = scan.meta
    if increment is not None:
        predictions = scan.positions(increment)
        fraction = m["fraction"][increment]
        endpoint = increment == m["hot_increment"]
    else:
        predictions = scan.at_fraction(fraction)
        endpoint = fraction == 1
        if endpoint:
            increment = m["hot_increment"]
    target = "endpoint" if endpoint else "intermediate"
    if m["control"]:
        target = "control"
    key = dict(
        experiment=m["experiment"],
        target=target,
        target_c=target_c,
        fraction=fraction,
        increment=increment,
    )
    rows = [
        dict(**key, **r) for r in compare_positions(scan, read_list(gt), predictions)
    ]
    summary = dict(
        **key,
        protein=m["protein"],
        profile=m["profile"],
        start_c=m["start_c"],
        hot_c=m["hot_c"],
        method=m["method"],
        trajectory=m["trajectory"],
        amplitude=m["amplitude"],
        confidence=m["confidence"],
        pairs=m["pairs"],
        tracks=m["tracks"],
        named=m["named"],
        gt_list=gt.name,
        gt_sha256=digest(gt),
        start_sha256=m["start_list_sha256"],
        **metrics(rows),
    )
    return summary, rows


def groups(results):
    """Pool label comparisons within each target class, never mixing controls."""
    buckets = defaultdict(list)
    for summary, rows in results:
        target = summary["target"]
        buckets[target, "all"].append((summary, rows))
        for key in ("protein", "profile"):
            if summary[key]:
                buckets[target, summary[key]].append((summary, rows))
    for (target, group), members in buckets.items():
        scans = {summary["experiment"]: summary for summary, _ in members}
        rows = [r for _, data in members for r in data]
        yield dict(
            target=target,
            group=group,
            scans=len(scans),
            lists=len(members),
            tracks=sum(s["tracks"] for s in scans.values()),
            named=sum(s["named"] for s in scans.values()),
            **metrics(rows),
        )
