"""Audit matched experiments and prepare compact tables for the report and notebooks."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median

from nmr_tracks.artifacts import locations, read_csv, read_scan, write_csv

from .experimental import BASELINES, CONDITIONS
from .holdout import FOLDS
from .synthetic import AMPLITUDES, FITS, conditions, summarize

EXAMPLE = "GB3/GB3_unstable_25_to_37.7"
LABEL = "D22N-H"
CONTRASTS = (
    ("linear-variable", "linear-constant"),
    ("curved-variable", "curved-constant"),
    ("curved-variable", "linear-variable"),
)


def eligible_rows(rows):
    """Align the same assignment, acquisition and reference temperature across fits."""
    pairs = {}
    for row in rows:
        status = row["status"]
        if status in ("missing_start", "missing_target", "outside_window"):
            continue
        if status not in ("unmatched", "within", "outside_tolerance"):
            raise ValueError(f"Unknown comparison status {status}")
        key = (row["target"], row["experiment"], row["target_c"], row["assignment"])
        if key in pairs:
            raise ValueError(f"Duplicate comparison {key}")
        if status != "unmatched":
            hit = (
                abs(float(row["err_h"])) <= 0.020 and abs(float(row["err_n"])) <= 0.150
            )
            if hit != (status == "within"):
                raise ValueError(f"Inconsistent tolerance status {key}")
        pairs[key] = row
    return pairs


def check_targets(rows, pairs):
    """Verify all per-list counts and identify the lists by content, not filename."""
    counts = defaultdict(Counter)
    for key, row in pairs.items():
        counts[key[:3]][row["status"]] += 1
    targets = {}
    for row in rows:
        key = (row["target"], row["experiment"], row["target_c"])
        if key in targets:
            raise ValueError(f"Duplicate target {key}")
        targets[key] = (row["start_sha256"], row["gt_sha256"], row["fraction"])
        statuses = counts[key]
        if statuses.total() != int(row["eligible"]) or any(
            statuses[k] != int(row[k])
            for k in ("within", "outside_tolerance", "unmatched")
        ):
            raise ValueError(f"Inconsistent per-list counts for {key}")
    if set(counts) != set(targets):
        raise ValueError("Unexpected target list in comparisons")
    return targets


def contrasts(results):
    """Count wins and losses on paired labels and separately on entire scans."""
    for first, second in CONTRASTS:
        left, right = results[first], results[second]
        if left.keys() != right.keys():
            raise ValueError(f"Different eligibility sets for {first} and {second}")
        for target in ("endpoint", "intermediate", "control"):
            counts = Counter()
            differences = Counter()
            totals = Counter()
            for key, row in left.items():
                if key[0] != target:
                    continue
                a = row["status"] == "within"
                b = right[key]["status"] == "within"
                counts[a, b] += 1
                differences[key[1]] += int(a) - int(b)
                totals[key[1]] += 1
            # Descriptive sensitivity to one acquisition, including all its lists.
            leave_one_out = [
                (differences.total() - difference) / (counts.total() - totals[name])
                for name, difference in differences.items()
                if totals[name] < counts.total()
            ]
            yield dict(
                target=target,
                first=first,
                second=second,
                eligible=counts.total(),
                both=counts[True, True],
                neither=counts[False, False],
                first_only=counts[True, False],
                second_only=counts[False, True],
                scans_won=sum(d > 0 for d in differences.values()),
                scans_tied=sum(d == 0 for d in differences.values()),
                scans_lost=sum(d < 0 for d in differences.values()),
                min_leave_one_out=min(leave_one_out, default=None),
                max_leave_one_out=max(leave_one_out, default=None),
            )


def example_tables(root, out, pairs):
    """One named example, chosen to show why the lists cannot determine curvature."""
    series = []
    for shape in ("linear", "curved"):
        scan = read_scan(root / f"{shape}-variable" / "paired" / EXAMPLE, "paired")
        (track,) = [p for p in scan.tracks if p["assignment"] == LABEL]
        for j, fraction in enumerate(scan.meta["fraction"]):
            series.append(
                dict(
                    experiment=EXAMPLE,
                    assignment=LABEL,
                    trajectory=shape,
                    track=track["track"],
                    increment=j,
                    fraction=fraction,
                    h_ppm=track["h"][j],
                    n_ppm=track["n"][j],
                    height=track["height"][j],
                    measured=scan.meta["measured"][j],
                )
            )
    write_csv(out / "example.csv", series)
    refs = []
    for (_, name, temp, label), row in pairs.items():
        if name != EXAMPLE or label != LABEL:
            continue
        if not refs:
            refs.append(
                dict(
                    temperature=scan.meta["start_c"],
                    fraction=0,
                    h_ppm=row["ref_h_start"],
                    n_ppm=row["ref_n_start"],
                )
            )
        refs.append(
            dict(
                temperature=temp,
                fraction=row["fraction"],
                h_ppm=row["ref_h"],
                n_ppm=row["ref_n"],
            )
        )
    write_csv(out / "example-lists.csv", refs)


def check_sources(raw, trajectory, amplitude, sources, *, physics=False):
    """Require the same inputs, schedule, selection and checkpoints across all fits."""
    scans = locations(raw)
    if len(scans) != 40:
        raise ValueError("This report expects all 40 catalog scans")
    if sources and set(sources) != {str(p) for p in scans}:
        raise ValueError("Acquisition names changed between fits")
    for path in scans:
        meta = json.loads((raw / path / "metadata.json").read_text())
        name = str(path)
        if (
            meta["experiment"] != name
            or meta["trajectory"] != trajectory
            or meta["amplitude"] != amplitude
            or meta["stage"] != "raw"
            or meta["confidence"] != (None if physics else 0.5)
            or physics != (meta["checkpoints"] == {})
            or meta["min_bend_hz"] != 0
        ):
            raise ValueError(f"Unexpected prediction settings for {name}")
        inputs = dict(
            experiment=name,
            sha256=meta["source_sha256"],
            mode=meta["mode"],
            profile=meta["profile"],
            pairs=meta["pairs"],
            h_mhz=meta["h_mhz"],
            n_mhz=meta["n_mhz"],
            hot_increment=meta["hot_increment"],
        )
        if not physics:
            inputs["detector"] = meta["checkpoints"]["detector"]
        if trajectory == "curved" and not physics:
            inputs["temporal"] = meta["checkpoints"]["temporal"]
        record = sources.setdefault(name, {})
        if any(record.get(k, value) != value for k, value in inputs.items()):
            raise ValueError(f"Acquisition or model changed for {name}")
        record.update(inputs)


def analytical(root, out, sources, targets, reference):
    """Keep these scans separate from the four fixed-network comparisons."""
    scans = []
    for shape in BASELINES:
        folder = root / f"physics-{shape}-variable"
        check_sources(folder / "raw", shape, "variable", sources, physics=True)
        scores = folder / "evaluation"
        rows = read_csv(scores / "summary.csv")
        pairs = eligible_rows(read_csv(scores / "comparisons.csv"))
        if pairs.keys() != reference.keys() or check_targets(rows, pairs) != targets:
            raise ValueError(f"Different analytical benchmark labels for {shape}")
        if any(
            r["trajectory"] != shape
            or r["amplitude"] != "variable"
            or not r["method"].startswith("physics")
            for r in rows
        ):
            raise ValueError(f"Unexpected analytical fit for {shape}")
        scans.extend(rows)
    write_csv(out / "analytical.csv", scans)


def dispersion(scans, pairs):
    """Compare displacements of the same labels over repeated nominal intervals."""
    intervals = defaultdict(set)
    for r in scans:
        if r["target"] == "endpoint":
            key = r["protein"], r["start_c"], r["hot_c"]
            intervals[key].add(r["experiment"])
    endpoints = defaultdict(dict)
    for model, results in pairs.items():
        for (target, name, _, label), row in results.items():
            if target == "endpoint":
                endpoints[model, name][label] = row

    for (protein, start, hot), names in intervals.items():
        if len(names) < 2:
            continue
        # The comparison requires the same labels in every model and scan.
        members = [endpoints[model, name] for model in pairs for name in sorted(names)]
        eligible = set.intersection(*(set(group) for group in members))
        complete = [
            label
            for label in sorted(eligible)
            if all(group[label]["track"] for group in members)
        ]
        for shape, amplitude in CONDITIONS:
            model = f"{shape}-{amplitude}"
            summary = dict(
                protein=protein,
                start_c=start,
                hot_c=hot,
                scans=len(names),
                trajectory=shape,
                amplitude=amplitude,
                eligible=len(eligible),
                complete=len(complete),
            )
            for axis in ("h", "n"):
                deviations = []
                for label in complete:
                    field = f"predicted_{axis}_hz"
                    values = [
                        float(endpoints[model, name][label][field]) for name in names
                    ]
                    center = median(values)
                    deviations.append(median(abs(x - center) for x in values))
                summary[f"{axis}_median_mad_hz"] = (
                    median(deviations) if deviations else None
                )
            yield summary


def experimental(root, out):
    groups, scans, sources, pairs = [], [], {}, {}
    targets = None
    for trajectory, amplitude in CONDITIONS:
        name = f"{trajectory}-{amplitude}"
        folder = root / name
        evaluation = folder / "evaluation"
        rows = read_csv(evaluation / "summary.csv")
        pairs[name] = eligible_rows(read_csv(evaluation / "comparisons.csv"))
        current = check_targets(rows, pairs[name])
        if targets is not None and current != targets:
            raise ValueError(f"Target lists or fractions changed in {name}")
        targets = current
        check_sources(folder / "raw", trajectory, amplitude, sources)
        if {r["experiment"] for r in rows} != sources.keys():
            raise ValueError(f"Missing experimental scores in {name}")
        reference_counts = Counter(k[0] for k in pairs[name])
        for r in read_csv(evaluation / "groups.csv"):
            if (
                r["group"] == "all"
                and int(r["eligible"]) != reference_counts[r["target"]]
            ):
                raise ValueError(f"Invalid comparison count in {name}")
            groups.append(dict(trajectory=trajectory, amplitude=amplitude, **r))
        for r in rows:
            if r["trajectory"] != trajectory or r["amplitude"] != amplitude:
                raise ValueError(f"Mislabelled condition in {name}")
            scans.append(r)
    write_csv(out / "inputs.csv", list(sources.values()))
    write_csv(out / "scans.csv", scans)
    write_csv(out / "groups.csv", groups)
    write_csv(out / "contrasts.csv", list(contrasts(pairs)))
    write_csv(out / "dispersion.csv", list(dispersion(scans, pairs)))
    analytical(root, out, sources, targets, pairs["linear-variable"])
    example_tables(root, out, pairs["curved-variable"])
    return list(sources.values())


def check_matrix(rows):
    """Catch missing, duplicated or mislabeled scans even when totals agree."""
    expected = [
        dict(**case, fit=fit, fit_amplitude=amp, confidence=0.5)
        for case in conditions()
        for fit, amp in product(FITS, AMPLITUDES)
    ]
    if len(rows) != len(expected):
        raise ValueError("Incomplete matrix of synthetic conditions")
    for index, (row, design) in enumerate(zip(rows, expected, strict=True)):
        if any(str(row[k]) != str(value) for k, value in design.items()):
            raise ValueError(f"Unexpected synthetic condition at row {index + 1}")
        true, predicted, hits, joint = (
            int(row[k]) for k in ("true", "predicted", "hits", "height_hits")
        )
        if true != (50 if design["crowded"] else 15) or not (
            0 <= joint <= hits <= min(true, predicted)
        ):
            raise ValueError(f"Impossible synthetic counts at row {index + 1}")


def synthetic(root, out, sources):
    settings = json.loads((root / "synthetic" / "settings.json").read_text())
    for model in ("detector", "temporal"):
        if any(source[model] != settings[model] for source in sources):
            raise ValueError(f"Different {model} checkpoints across experiments")
    rows = read_csv(root / "synthetic" / "scans.csv")
    check_matrix(rows)
    sums = list(summarize(rows))
    if len(sums) != 24 or any(r["scans"] != 96 or r["true"] != 3120 for r in sums):
        raise ValueError("Incomplete matrix of synthetic conditions")
    write_csv(out / "synthetic-scans.csv", rows)
    write_csv(out / "synthetic.csv", sums)


def signal_scores(rows, sources):
    """Pool squared errors over folds within a scan before comparing models."""
    manifest = {s["experiment"]: s for s in sources}
    groups = defaultdict(list)
    observed = {}
    for r in rows:
        name, shape, amp = r["experiment"], r["trajectory"], r["amplitude"]
        source = manifest[name]
        fields = ["mode", "profile", "sha256", "detector"]
        if shape == "curved":
            fields.append("temporal")
        if any(source[k] != r[k] for k in fields) or float(r["confidence"]) != 0.5:
            raise ValueError(f"Different signal inputs for {name}")
        key = name, int(r["fold"])
        target = int(r["withheld"]), float(r["energy"])
        if observed.setdefault(key, target) != target:
            raise ValueError(f"Different held-out samples for {name}")
        groups[name, shape, amp].append(r)
    if set(groups) != {(name, *fit) for name in manifest for fit in CONDITIONS}:
        raise ValueError("Incomplete matrix of signal refits")
    for (name, trajectory, amplitude), folds in groups.items():
        if sorted(int(r["fold"]) for r in folds) != list(range(1, FOLDS + 1)):
            raise ValueError(f"Invalid fold coverage for {name}")
        energy = sum(float(r["energy"]) for r in folds)
        error = sum(float(r["error"]) for r in folds)
        if not (
            math.isfinite(energy) and energy > 0 and math.isfinite(error) and error >= 0
        ):
            raise ValueError(f"Invalid signal energy for {name}")
        yield dict(
            experiment=name,
            protein=folds[0]["protein"],
            control=folds[0]["control"],
            trajectory=trajectory,
            amplitude=amplitude,
            observed=sum(int(r["withheld"]) for r in folds),
            energy=energy,
            error=error,
            explained=1 - error / energy,
        )


def signal(root, out, sources):
    rows = read_csv(root / "holdout" / "folds.csv")
    scores = list(signal_scores(rows, sources))
    write_csv(out / "signal.csv", scores)
    # Keep file and model checksums once in inputs.csv.
    fields = (
        "experiment",
        "trajectory",
        "amplitude",
        "fold",
        "withheld",
        "tracks",
        "energy",
        "error",
    )
    write_csv(out / "signal-folds.csv", [{k: row[k] for k in fields} for row in rows])


def gb1_checks(root, out, sources):
    """Verify that the perturbed scans use the same inputs as the main study."""
    folder = root / "gb1-checks"
    manifest = json.loads((folder / "inputs.json").read_text())
    gb1 = [r for r in read_csv(out / "scans.csv") if r["protein"] == "GB1"]
    expected = {r["experiment"]: r["start_sha256"] for r in gb1}
    if manifest["lists"] != expected:
        raise ValueError("GB1 starting lists differ from the main comparison")
    for r in sources:
        if r["experiment"] in expected and (
            manifest["sources"][r["experiment"]] != r["sha256"]
            or any(manifest[key] != r[key] for key in ("detector", "temporal"))
        ):
            raise ValueError(f"Different GB1 inputs for {r['experiment']}")

    gain = read_csv(folder / "gain_recovery.csv")
    steps = read_csv(folder / "stepped_controls.csv")
    for shape, height in CONDITIONS:

        def matches(row):
            return (row["trajectory"], row["amplitude"]) == (shape, height)

        naming = {
            r["experiment"]: r["named"]
            for r in gb1
            if r["target"] == "endpoint" and matches(r)
        }
        counts = {r["experiment"]: r["named"] for r in gain if matches(r)}
        if len(naming) != 5 or counts != naming:
            raise ValueError(f"Incorrect GB1 gain study for {shape} {height}")
        plateaus = {
            (r["start_c"], r["hot_c"], r["interior_c"]) for r in steps if matches(r)
        }
        if len(plateaus) != 20:
            raise ValueError(f"Incomplete GB1 plateau study for {shape} {height}")
    if len(steps) != 80 or len(gain) != 20:
        raise ValueError("Unexpected GB1 controls")
    write_csv(out / "gain-recovery.csv", gain)
    write_csv(out / "stepped-controls.csv", steps)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "root",
        type=Path,
        help="directory with the six measured fits, gb1-checks/, synthetic/ and holdout/",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = experimental(args.root, args.out)
    gb1_checks(args.root, args.out, sources)
    synthetic(args.root, args.out, sources)
    signal(args.root, args.out, sources)


if __name__ == "__main__":
    main()
