"""Paired changes on stable-list references for the same label and scan."""

import json
from collections import Counter, defaultdict

import numpy as np

from benchmarks.tables import check_targets, eligible_rows
from nmr_tracks.artifacts import Scan, locations, read_csv, read_scan, write_csv
from nmr_tracks.scoring import compare_positions, statistics

from .run import CUTOFF


def expected_method(fit):
    """Translate the study intervention into the estimator's saved method."""
    curved = fit["trajectory"] == "curved"
    if fit["detector"] == "analytical":
        return "physics_flexible" if curved else "physics"
    if curved and not fit["temporal"]:
        return "neural_flexible"
    method = "temporal" if curved else "neural"
    return (
        method + {"off": "", "fixed": "_fixed", "full": "_refined"}[fit["optimization"]]
    )


def read_model(folder, settings, plan):
    scores = folder / "evaluation"
    pairs = eligible_rows(read_csv(scores / "comparisons.csv"))
    targets = check_targets(read_csv(scores / "summary.csv"), pairs)
    sources = {}
    raw = folder / "raw"
    fit = settings["fit"]
    method = expected_method(fit)
    confidence = CUTOFF if fit["detector"] == "neural" else None
    known_files = set(plan["inputs"].values())
    if any(
        start not in known_files or gt not in known_files
        for start, gt, _ in targets.values()
    ):
        raise ValueError(f"Undeclared start or reference list in {folder}")
    for path in locations(raw):
        m = json.loads((raw / path / "metadata.json").read_text())
        if (
            m["experiment"] != str(path)
            or m["stage"] != "raw"
            or m["source_sha256"] != plan["inputs"].get(m["source"])
            or m["checkpoints"] != settings["checkpoints"]
            or m["method"] != method
            or m["confidence"] != confidence
            or m["min_bend_hz"] != 0
            or m.get("min_height") is not None
            or m["trajectory"] != fit["trajectory"]
            or m["amplitude"] != "variable"
            or m.get("position_points") != fit["position_points"]
        ):
            raise ValueError(f"Different prediction settings for {folder / path}")
        sources[str(path)] = {
            k: m[k]
            for k in (
                "source_sha256",
                "mode",
                "carriers",
                "h_mhz",
                "n_mhz",
                "h_left",
                "h_right",
                "profile",
                "measured",
                "fraction",
                "t1_s",
                "hot_increment",
            )
        }
    if len(sources) != plan["cases"] or set(sources) != {key[1] for key in targets}:
        raise ValueError(f"Missing measured scans in {folder}")
    return pairs, (sources, targets)


def identities(scan):
    return [(t["track"], t["neural_score"]) for t in scan.tracks]


def replay_start(first, second, pairs):
    """Apply the direct fit's initial names to the same IDs after optimization."""
    target_lists = defaultdict(lambda: defaultdict(dict))
    for (kind, name, temp, label), row in pairs.items():
        target_lists[name][kind, temp, float(row["fraction"])][label] = (
            float(row["ref_h"]),
            float(row["ref_n"]),
        )

    result = {}
    for path in locations(first / "paired"):
        before = read_scan(first / "paired" / path, "paired")
        after = read_scan(second / "raw" / path, "raw")
        name = str(path)

        # Reordering, dropping or adding a candidate invalidates this comparison.
        if not after.meta["method"].endswith("_fixed") or identities(
            before
        ) != identities(after):
            raise ValueError(f"Candidate IDs or neural scores differ for {name}")
        # compare_positions uses the assignment table alone for identity.
        linked = Scan(after.meta, after.tracks, before.annotations)
        for (kind, temp, fraction), targets in target_lists[name].items():
            at = linked.at_fraction(fraction)
            for row in compare_positions(linked, targets, at):
                key = kind, name, temp, row["assignment"]
                if key in pairs:
                    if str(row["track"] or "") != pairs[key]["track"]:
                        raise ValueError(f"Assignment changed during replay at {key}")
                    result[key] = row
    if result.keys() != pairs.keys():
        raise ValueError("Incomplete fixed-assignment replay")
    return result


def changes(rows):
    counts = Counter(
        (a["status"] == "within", b["status"] == "within") for a, b in rows
    )
    common = [(a, b) for a, b in rows if a["track"] and b["track"]]
    gained = counts[False, True]
    lost = counts[True, False]
    summary = dict(
        eligible=len(rows),
        hits_before=counts[True, True] + lost,
        hits_after=counts[True, True] + gained,
        gained=gained,
        lost=lost,
        gained_from_unmatched=sum(
            not a["track"] and b["status"] == "within" for a, b in rows
        ),
        lost_to_unmatched=sum(
            a["status"] == "within" and not b["track"] for a, b in rows
        ),
        difference_pp=100 * (gained - lost) / len(rows),
        assigned_before=sum(bool(a["track"]) for a, _ in rows),
        assigned_after=sum(bool(b["track"]) for _, b in rows),
        assigned_both=len(common),
    )
    for axis in ("h", "n"):
        reference = np.array([float(a[f"gt_{axis}_hz"]) for a, _ in common])
        for i, side in enumerate(("before", "after")):
            shifts = np.array([float(row[i][f"predicted_{axis}_hz"]) for row in common])
            mae, correlation = statistics(reference, shifts)
            summary[f"{axis}_mae_{side}_hz"] = mae
            summary[f"{axis}_pearson_r_{side}"] = correlation
    return summary


def contrast(before, after, key):
    """Compare eligible names. Separate controls and pool lists within each scan."""
    if before.keys() != after.keys():
        raise ValueError("Different eligible labels between models")
    groups = defaultdict(lambda: defaultdict(list))
    for (target, experiment, temp, label), a in before.items():
        b = after[target, experiment, temp, label]
        if any(
            float(a[k]) != float(b[k])
            for k in ("ref_h_start", "ref_n_start", "ref_h", "ref_n")
        ):
            raise ValueError(
                f"Different reference coordinates for {experiment} {label}"
            )
        groups[target][experiment].append((a, b))
    summaries, scans = [], []
    for target, by_scan in groups.items():
        results = [
            dict(**key, target=target, experiment=name, **changes(rows))
            for name, rows in by_scan.items()
        ]
        scans.extend(results)
        signs = [row["hits_after"] - row["hits_before"] for row in results]
        # A scan can contribute several lists and many correlated names.
        n = sum(r["eligible"] for r in results)
        total = sum(signs)
        without_scan = [
            100 * (total - change) / (n - row["eligible"])
            for row, change in zip(results, signs, strict=True)
            if row["eligible"] < n
        ]
        summaries.append(
            dict(
                **key,
                target=target,
                scans=len(results),
                **changes([r for rows in by_scan.values() for r in rows]),
                won=sum(d > 0 for d in signs),
                tied=signs.count(0),
                lost_scans=sum(d < 0 for d in signs),
                min_leave_one_out_pp=min(without_scan, default=None),
                max_leave_one_out_pp=max(without_scan, default=None),
            )
        )
    return summaries, scans


def frozen_shifts(before, after, pair):
    """Share the shifts needed for a paired error analysis without the peak lists."""
    for key, a in before.items():
        target, experiment, _, _ = key
        if target != "endpoint" or not a["track"]:
            continue
        b = after[key]
        row = dict(
            before=pair["before"],
            after=pair["after"],
            experiment=experiment,
            track=a["track"],
        )
        for axis in ("h", "n"):
            row[f"gt_{axis}_hz"] = a[f"gt_{axis}_hz"]
            row[f"before_{axis}_hz"] = a[f"predicted_{axis}_hz"]
            row[f"after_{axis}_hz"] = b[f"predicted_{axis}_hz"]
        yield row


def measured(root, plan, out):
    scores = {}
    reference = None
    for name, settings in plan["models"].items():
        scores[name], inputs = read_model(root / name, settings, plan)
        if reference is not None and inputs != reference:
            raise ValueError(f"Measured inputs or target lists differ for {name}")
        reference = inputs
    summaries, scans, shifts = [], [], []
    for pair in plan["comparisons"]:
        a, b = pair["before"], pair["after"]
        versions = {"per_fit": scores[b]}
        if plan["models"][b]["fit"]["optimization"] == "fixed":
            versions["frozen"] = replay_start(root / a, root / b, scores[a])
            shifts.extend(frozen_shifts(scores[a], versions["frozen"], pair))
        for method, rows in versions.items():
            pooled, details = contrast(
                scores[a], rows, dict(**pair, assignments=method)
            )
            summaries.extend(pooled)
            scans.extend(details)
    write_csv(out / "measured.csv", summaries)
    write_csv(out / "measured-scans.csv", scans)
    if shifts:
        write_csv(out / "frozen-shifts.csv", shifts)
