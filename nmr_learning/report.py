"""Reproduce the training and synthetic test figure from the downloaded reports."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from nmr_tracks.figures import GRID, INK, MUTED, TEAL, WARM, displacements, examples

PURPLE = "#655C99"


def plot(folder):
    with (folder / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    metrics = json.loads((folder / "metrics.json").read_text())

    def values(field):
        return [float(r[field]) for r in history]

    selected = metrics["validation"]["step"]
    test = metrics["test"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
    fig.subplots_adjust(left=0.07, right=0.97, wspace=0.23, top=0.70, bottom=0.20)
    fig.text(
        0.055,
        0.88,
        "Learning both ends of a moving peak",
        fontsize=18,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.80,
        f"{metrics['steps'] * metrics['batch_size']:,} synthetic training patches"
        f"     /     {test['spectra']:,} independent test patches"
        f"     /     {metrics['device']}",
        color=MUTED,
        fontsize=11,
    )
    left.set_title(
        "Validation at each checkpoint", loc="left", fontweight="bold", color=INK
    )
    left.axvline(selected, color=MUTED, alpha=0.6, linestyle="--", linewidth=1)
    for field, name, color in [
        ("precision", "Precision", PURPLE),
        ("recall", "Recall", WARM),
        ("f1", "F1", TEAL),
    ]:
        left.plot(
            values("step"),
            values(field),
            label=name,
            color=color,
            lw=2,
            marker="o",
            ms=3.5,
        )
    left.set_xlabel("Optimizer step", color=INK, labelpad=5)
    left.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(
        ncol=3,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.025, -0.22),
        labelcolor=INK,
        fontsize=9,
        columnspacing=1.2,
    )
    left.grid(axis="y", color=GRID)
    right.set_title(
        "Test F1 by temperature profile", loc="left", fontweight="bold", color=INK
    )
    labels = ["Linear", "Exponential", "Cycle", "Control", "All profiles"]
    results = [
        metrics["test_by_profile"][p]
        for p in ("linear", "exponential", "cycle", "control")
    ]
    results.append(test)
    y = np.arange(len(labels))
    right.barh(y, np.ones_like(y), color="#EAF0F2", height=0.6)
    right.barh(y, [r["f1"] for r in results], color=[TEAL] * 4 + [INK], height=0.6)
    right.set_yticks(y, labels)
    right.set_xlim(0, 1)
    right.set_xticks([])
    right.invert_yaxis()
    for i, result in enumerate(results):
        score = result["f1"]
        inside = score >= 0.35
        right.text(
            score - 0.025 if inside else score + 0.025,
            i,
            f"{score:.1%}",
            color="white" if inside else INK,
            ha="right" if inside else "left",
            va="center",
            fontweight="bold",
            fontsize=10,
        )
    right.text(
        0,
        -0.15,
        f"Selected step {selected:,}    ·    Threshold {test['threshold']:.2f}",
        transform=right.transAxes,
        fontsize=10,
        color=INK,
    )
    right.text(
        0,
        -0.29,
        f"{test['hits']:,} simultaneous hits on {test['true']:,} true peaks",
        transform=right.transAxes,
        fontsize=10,
        color=MUTED,
    )
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=5, labelsize=9, colors=MUTED)
    fig.savefig(folder / "training.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("learning"))
    parser.add_argument(
        "--experimental", action="store_true", help="also plot the full ETH batch"
    )
    args = parser.parse_args()
    plot(args.folder)
    if args.experimental:
        examples(args.folder / "refined")
        displacements(args.folder / "refined")
