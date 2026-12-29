"""Plot paired changes on the changing-temperature acquisitions, with no raw data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from benchmarks.generate import catalog
from nmr_tracks.artifacts import read_csv

INK = "#19324B"
TEAL = "#00796E"
RUST = "#BD502B"


def changes(folder):
    endpoints = {
        row["experiment"]: row
        for row in read_csv(folder / "measured-scans.csv")
        if row["before"] == "previous"
        and row["after"] == "calibrated"
        and row["target"] == "endpoint"
    }
    signal = {row["experiment"]: row for row in read_csv(folder / "signal-scans.csv")}
    for exp, p in catalog():
        if exp.control:
            continue
        row = endpoints[exp.name]
        screening = " •" if row["split"] == "check" else " \u2002"
        heating = {"cycle": "cycle", "linear": "ramp", "exponential": "exp."}[p.profile]
        if p.slow:
            heating = "slow ramp"
        label = f"{p.protein}   {p.start_c:g} → {p.hot_c:g}°   {heating}   {p.pairs}{screening}"
        yield (
            label,
            (
                int(row["hits_after"]) - int(row["hits_before"]),
                float(row["h_mae_before_hz"]) - float(row["h_mae_after_hz"]),
                float(row["n_mae_before_hz"]) - float(row["n_mae_after_hz"]),
                float(signal[exp.name]["difference_pp"]),
            ),
        )


def draw(folder, out):
    names, values = zip(*changes(folder), strict=True)
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(13.6, 10.2))
    fig.subplots_adjust(left=0.28, right=0.975, top=0.835, bottom=0.125, wspace=0.24)
    fig.text(
        0.035,
        0.946,
        "What changed on each heating scan?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.906,
        "Curved fits with variable heights    /    Both networks retrained on calibrated spectra",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.035,
        0.862,
        "Protein   °C   schedule   pairs",
        color=INK,
        fontsize=11,
        weight="bold",
    )
    headings = (
        "Endpoint hits\nchange in count",
        "¹H shift error\ndecrease in Hz",
        "¹⁵N shift error\ndecrease in Hz",
        "Held-out signal\ngain in percentage points",
    )
    for i, (ax, x, title) in enumerate(
        zip(axes, np.asarray(values).T, headings, strict=True)
    ):
        for j in range(len(names)):
            if j % 2:
                ax.axhspan(j - 0.5, j + 0.5, color="#F1F5F8", linewidth=0, zorder=-3)
        for j in range(1, len(names)):
            if names[j][:3] != names[j - 1][:3]:
                ax.axhline(j - 0.5, color="#9FB4C3", linewidth=1)
        ax.axvline(0, color=INK, linewidth=0.9, zorder=-1)
        # Keep the small changes visible on a linear scale. Label off-scale bars.
        limit = 0.45 if i == 3 else np.inf
        bars = np.clip(x, -limit, limit)
        ax.barh(y, bars, color=np.where(x > 0, TEAL, RUST), height=0.58)
        for j in np.flatnonzero(bars != x):
            positive = x[j] > 0
            ax.scatter(
                bars[j],
                y[j],
                marker=">" if positive else "<",
                color=TEAL if positive else RUST,
                s=85,
                clip_on=False,
                zorder=3,
            )
            ax.text(
                bars[j] / 2,
                y[j],
                f"{x[j]:+.2f}".replace("-", "−"),
                color="white",
                weight="bold",
                va="center",
                ha="center",
                fontsize=9.6,
            )
        zero = np.abs(x) < 1e-10
        ax.scatter(np.zeros(zero.sum()), y[zero], color="#66849B", s=14, zorder=2)
        ax.set_title(title, fontsize=10.4, weight="bold", color=INK, pad=10)
        bound = 1.1 * max(np.max(abs(bars)), 1 if i == 0 else 0.001)
        ax.set_xlim(-bound, bound)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=i == 0, symmetric=True))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=INK, pad=7, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#C8D6DE", linewidth=0.6)
    axes[0].set_yticks(y, names)
    fig.text(0.035, 0.055, "← Previous better", color=RUST, fontsize=11, weight="bold")
    fig.text(0.186, 0.055, "Retrained better →", color=TEAL, fontsize=11, weight="bold")
    fig.text(
        0.35,
        0.055,
        "•  Internal check      |      Shared labels for errors      |      Arrowheads mark off-scale bars",
        color=INK,
        fontsize=11,
    )
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.tables, args.out)


if __name__ == "__main__":
    main()
