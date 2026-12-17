"""Summarize paired full-spectrum simulations and show an example with truth."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from nmr_tracks import estimate
from nmr_tracks.evaluation import records
from nmr_tracks.figures import GRID, INK, MUTED, TEAL, WARM, _style

from .trajectory_benchmark import ENVELOPES, cases, match, simulate


def summary(rows):
    """Pool detection counts. Give scans equal weight for paired error medians."""
    groups = defaultdict(list)
    for r in rows:
        for label in (
            "all",
            r["profile"],
            "with_gaps" if r["missing"] == "True" else "complete",
            "crowded" if r["crowded"] == "True" else "isolated",
            r["n"] + "_pairs",
            "zero_delay" if float(r["delay"]) == 0 else "half_dwell",
        ):
            groups[r["curved"], label, r["method"]].append(r)
    for (curved, label, method), group in groups.items():
        counts = {
            key: sum(int(r[key]) for r in group)
            for key in (
                "true",
                "predicted",
                "hits",
                "interior_hits",
                "height_hits",
                "paired",
            )
        }
        true, predicted, hits = counts["true"], counts["predicted"], counts["hits"]
        row = dict(
            curved=curved,
            group=label,
            method=method,
            scans=len(group),
            **counts,
            precision=hits / max(1, predicted),
            recall=hits / true,
            f1=2 * hits / (true + predicted),
            interior_f1=2 * counts["interior_hits"] / (true + predicted),
            position_and_height_recall=counts["height_hits"] / true,
        )
        for field in (
            "interior_rms_h",
            "interior_rms_n",
            "height_relative_rms",
            "gap_rms_h",
            "gap_rms_n",
            "gap_height_rms",
            *(name + "_rms" for name in ENVELOPES),
        ):
            values = [float(r[field]) for r in group if r[field]]
            row[field] = np.median(values) if values else None
        yield row


def write_summary(folder):
    rows = list(summary(records(folder, "benchmark")))
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def _series(path, height):
    return np.column_stack((path, height))


def examples(folder, detector, trajectory):
    """Show the brightest shared example in each of three amplitude classes."""
    case = next(
        p
        for p in cases()
        if p["profile"] == "cycle"
        and p["n"] == 128
        and p["curved"]
        and not p["crowded"]
        and p["missing"]
        and p["delay"] == 0.5
    )
    sample = simulate(**case)
    s = sample.spectrum
    baseline = estimate(s, "cycle", weights=detector)
    result = estimate(s, "cycle", weights=detector, trajectory_weights=trajectory)
    old = match(sample.path, baseline.coordinates())
    new = match(sample.path, result.coordinates())
    common = sorted(old.keys() & new.keys())
    t = np.arange(len(s.signal))
    omitted = ~np.any(s.signal, axis=1)
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 8.3), sharex=True)
    fig.subplots_adjust(
        left=0.097, right=0.98, top=0.76, bottom=0.108, hspace=0.28, wspace=0.26
    )
    fig.text(
        0.055,
        0.93,
        "Recovering a curved path through heating and cooling",
        fontsize=20,
        color=INK,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.887,
        f"Simulated HSQC   /   15 peaks   /   {len(t) - omitted.sum()} of "
        f"{len(t)} pairs observed   /   seed {case['seed']}",
        color=MUTED,
        fontsize=11,
    )
    labels = ["¹H  /  ppm", "¹⁵N  /  ppm", "Height  /  noise"]
    for col, (name, title) in enumerate(
        [("decay", "Decay"), ("recovery", "Dip and recovery"), ("growth", "Growth")]
    ):
        k = max(
            (i for i in common if ENVELOPES[sample.envelope[i]] == name),
            key=lambda i: sample.height[i].mean(),
        )
        truth = _series(sample.path[k], sample.height[k])
        endpoint = _series(baseline.coordinates()[old[k]], baseline.heights()[old[k]])
        fit = _series(result.coordinates()[new[k]], result.heights()[new[k]])
        axes[0, col].set_title(
            f"{title}   ·   peak {k + 1}", fontsize=12, color=INK, loc="left", pad=10
        )
        for row, axis in enumerate(axes[:, col]):
            _style(axis)
            for j in t[omitted]:
                axis.axvspan(j - 0.5, j + 0.5, color="#e4ebee", lw=0, zorder=-1)
            axis.plot(t, truth[:, row], color=INK, lw=2.7)
            axis.plot(t, endpoint[:, row], color=WARM, lw=1.5, ls=(0, (4, 2)))
            axis.plot(
                t,
                fit[:, row],
                color=TEAL,
                lw=1,
                marker="o",
                ms=3.1,
                markevery=3,
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
            if col == 0:
                axis.set_ylabel(labels[row], color=INK, fontsize=10, labelpad=10)
            axis.set_xlim(-0.5, len(t) - 0.5)
            axis.set_xticks([0, 32, 64, 96, 127])
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_formatter(
                FormatStrFormatter(["%.3f", "%.2f", "%.0f"][row])
            )
            if row == 2:
                axis.set_ylim(bottom=0)
                axis.set_xlabel("Acquisition increment", color=MUTED, labelpad=6)
    fig.legend(
        handles=[
            Line2D([], [], lw=2.7, color=INK, label="Known trajectory"),
            Line2D([], [], ls="--", color=WARM, label="Endpoint model"),
            Line2D(
                [],
                [],
                color=TEAL,
                marker="o",
                ms=4,
                label="Temporal CNN and signal fit",
            ),
            Patch(facecolor=GRID, label="Missing pairs"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.047, 0.863),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=10,
        columnspacing=3.0,
    )
    fig.savefig(folder / "examples.png", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("learning/temporal"))
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    args = parser.parse_args()
    write_summary(args.folder)
    examples(args.folder, args.weights, args.folder / "trajectory.npz")


if __name__ == "__main__":
    main()
