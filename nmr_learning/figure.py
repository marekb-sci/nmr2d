"""Show two known trajectories in a crowded synthetic scan under three schedules."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from nmr_tracks.figures import GRID, HEAT, INK, MUTED, TEAL

from .benchmark import simulate


def plot(path):
    names = {
        "linear": "Linear ramp",
        "exponential": "Exponential heating",
        "cycle": "Heating and cooling",
    }
    fig, grid = plt.subplots(
        3,
        3,
        figsize=(12, 6.7),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [0.8, 2.0, 1.4]},
    )
    fig.subplots_adjust(
        left=0.1, right=0.98, bottom=0.15, top=0.79, hspace=0.18, wspace=0.07
    )
    fig.text(
        0.046,
        0.924,
        "A crossing pair in three synthetic acquisitions",
        color=INK,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.046,
        0.875,
        "The same two peaks move among 74 other lines. Shading shows signal magnitude on a log scale.",
        color=MUTED,
        fontsize=11,
    )
    colors = ("#F9B94A", "#FFFFFF")
    ink = ("#B14C21", "#28527F")
    n = 64
    for i, (profile, title) in enumerate(names.items()):
        s, truth, g = simulate(profile, n, "crowded", seed=76105)
        top, h, nitrogen = grid[:, i]
        for ax in grid[:, i]:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
            ax.set_axisbelow(True)
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_xticks([0, 16, 32, 48, 63])
            if ax != h:
                ax.grid(axis="y", color=GRID)
        top.set_title(
            title, fontsize=12, color=INK, loc="left", fontweight="bold", pad=8
        )
        top.plot(25 + 12.7 * g, color=TEAL, lw=2)
        top.set_yticks([25, 37.7])
        top.set_ylim(24, 39)
        signal = abs(s.signal).T
        left = s.proton(-0.5)
        right = s.proton(len(signal) - 0.5)
        h.imshow(
            np.log1p(signal),
            aspect="auto",
            origin="lower",
            cmap=HEAT,
            extent=(-0.5, n - 0.5, left, right),
            vmin=0.3,
            vmax=np.log1p(np.quantile(signal, 0.9997)),
            interpolation="bilinear",
        )
        h.set_ylim(9.405, 9.635)
        h.yaxis.set_major_locator(MaxNLocator(5))
        h.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        for k in (0, 1):
            h.plot(truth[k, :, 0], color=INK, lw=3, alpha=0.8)
            h.plot(truth[k, :, 0], color=colors[k], lw=1.6)
            nitrogen.plot(truth[k, :, 1], color=ink[k], lw=2.2)
            for axis, color in [(h, colors[k]), (nitrogen, ink[k])]:
                values = truth[k, :, 0 if axis == h else 1]
                axis.scatter(
                    range(4, n, 12),
                    values[4::12],
                    marker=("o", "D")[k],
                    color=color,
                    s=22,
                    zorder=4,
                    edgecolor=INK,
                    linewidth=0.6,
                )
        nitrogen.set_ylim(123.25, 123.80)
        nitrogen.set_yticks([123.3, 123.5, 123.7])
        nitrogen.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    for ax, label in zip(
        grid[:, 0], ("Nominal °C", "¹H (ppm)", "¹⁵N (ppm)"), strict=True
    ):
        ax.set_ylabel(label, color=INK, labelpad=10)
    grid[-1, 1].set_xlabel("Complex indirect increment", color=INK, labelpad=8)
    labels = [
        Line2D([], [], color=ink[k], marker=("o", "D")[k], label=f"Peak {k + 1}")
        for k in (0, 1)
    ]
    fig.legend(
        handles=labels,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.088, 0.012),
        ncol=2,
        labelcolor=INK,
    )
    fig.text(
        0.98,
        0.045,
        "Lines and symbols mark simulated truth",
        ha="right",
        color=MUTED,
        fontsize=9,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("learning/synthetic.png"))
    plot(parser.parse_args().out)
