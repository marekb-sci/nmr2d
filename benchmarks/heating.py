"""Pair identical peak populations across heating speeds and known or inferred curves."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from nmr_tracks import estimate

from .endpoints import match_tracks, position_hits, simulate


def assess(truth, predicted):
    """Use one starting assignment for both hit rates and all shift errors."""
    row, col = match_tracks(truth, predicted)
    correct = position_hits(truth[row], predicted[col])
    expected = truth[row, -1] - truth[row, 0]
    fitted = predicted[col, -1] - predicted[col, 0]
    nominal = np.median(abs(expected), axis=0) if len(row) else [None, None]
    error = np.median(abs(expected - fitted), axis=0) if len(row) else [None, None]
    return dict(
        true=len(truth),
        predicted=len(predicted),
        matching="start_only",
        assigned=len(row),
        hits=int(correct.all(axis=1).sum()),
        hot_hits=int(correct[:, -1].sum()),
        median_abs_delta_h=nominal[0],
        median_abs_delta_n=nominal[1],
        median_abs_error_delta_h=error[0],
        median_abs_error_delta_n=error[1],
    )


def study(weights, seeds=range(91300, 91310)):
    for seed in seeds:
        delay = 0.5 * (seed % 2)
        for scale in (0.4, 1.0):
            for rise in (0, 4, 11, 30):
                profile = "exponential" if rise else "linear"
                scan, truth, g = simulate(
                    profile,
                    128,
                    "crowded",
                    seed,
                    delay,
                    rise_pairs=rise or 11,
                    motion_scale=scale,
                )
                # The linear schedule is exact by construction. Keep the same
                # noise, line parameters and shifts for all four profiles.
                schedules = ["inferred", "supplied"] if rise else ["supplied"]
                for schedule in schedules:
                    fraction = g if schedule == "supplied" else None
                    result = estimate(scan, profile, fraction=fraction, weights=weights)
                    yield dict(
                        seed=seed,
                        delay=delay,
                        motion_scale=scale,
                        profile=profile,
                        rise_pairs=rise or "",
                        schedule=schedule,
                        fraction_rms=np.sqrt(
                            np.mean((result.schedule.fraction - g) ** 2)
                        ),
                        **assess(truth, result.coordinates()),
                    )


def summarize(rows):
    """Pool detections for F1 and give each spectrum equal weight for errors."""
    groups = defaultdict(list)
    for row in rows:
        key = row["motion_scale"], row["rise_pairs"] or "linear", row["schedule"]
        groups[key].append(row)
    for (scale, rise, schedule), group in groups.items():
        total = sum(int(r["true"]) + int(r["predicted"]) for r in group)

        def error(nucleus):
            field = f"median_abs_error_delta_{nucleus}"
            values = [float(r[field]) for r in group if r[field] not in ("", None)]
            return np.median(values) if values else np.nan

        yield dict(
            scale=scale,
            rise=rise,
            schedule=schedule,
            hot_f1=2 * sum(int(r["hot_hits"]) for r in group) / total,
            track_f1=2 * sum(int(r["hits"]) for r in group) / total,
            error_h=error("h"),
            error_n=error("n"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/heating.csv"))
    parser.add_argument(
        "--summary", type=Path, help="summarize an existing study CSV without refitting"
    )
    args = parser.parse_args()
    if args.summary:
        with args.summary.open() as stream:
            print("Scale  Rise    Schedule   Hot F1  Track F1   ΔH error   ΔN error")
            for row in summarize(csv.DictReader(stream)):
                print(
                    "{scale:5}  {rise:6}  {schedule:9}  {hot_f1:6.3f}  "
                    "{track_f1:8.3f}  {error_h:9.5f}  {error_n:9.5f}".format(**row)
                )
        return
    rows = []
    for row in study(args.weights):
        rows.append(row)
        if len(rows) % 14 == 0:
            print(f"Finished {len(rows)} of 140 fits", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
