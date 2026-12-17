"""Plot fitted trajectories, their fold variation and independent stable lists."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .evaluation import records
from .figures import GOLD, INK, MUTED, TEAL, WARM, _style

FIELDS = ("h_ppm", "n_ppm", "height_noise_units")
ERRORS = ("fold_rms_h_ppm", "fold_rms_n_ppm", "fold_rms_height")
LABELS = ("¹H  /  ppm", "¹⁵N  /  ppm", "Height  /  noise")
SHADE = "#b5e0dc"


def _read(folder, assignments):
    """Keep the original order of each scan, including any unmeasured pairs."""
    data = defaultdict(list)
    with gzip.open(folder / "trajectories.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            if r["assignment"] in assignments:
                data[r["experiment"], r["assignment"]].append(r)
    return data


def _curve(axis, x, points, i):
    y = np.array([float(r[FIELDS[i]]) for r in points])
    rms = np.array([float(r[ERRORS[i]] or "nan") for r in points])
    axis.fill_between(x, y - rms, y + rms, facecolor=SHADE, lw=0)
    axis.plot(x, y, color=TEAL, lw=1.9, zorder=3)


def _reference(axis, x, y):
    axis.scatter(
        x, float(y), s=32, marker="D", color=GOLD, edgecolor="white", lw=0.8, zorder=4
    )


def _format(axes):
    for (i, j), axis in np.ndenumerate(axes):
        _style(axis)
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_formatter(FormatStrFormatter(["%.3f", "%.2f", "%.0f"][i]))
        if j == 0:
            axis.set_ylabel(LABELS[i], color=INK, fontsize=10, labelpad=10)
        if i == 2:
            axis.set_ylim(bottom=0)
        axis.margins(x=0.025, y=0.14)


def _header(fig, title, caption, *, chord=False):
    fig.text(0.055, 0.929, title, fontsize=19, color=INK, fontweight="bold")
    fig.text(0.055, 0.886, caption, fontsize=10.5, color=MUTED)
    legend = [
        Line2D([], [], lw=2, color=TEAL, label="Estimated trajectory"),
        Patch(facecolor=SHADE, label="Fold RMS"),
        Line2D([], [], marker="D", ms=6, color=GOLD, ls="", label="Stable list"),
    ]
    if chord:
        legend.append(
            Line2D(
                [],
                [],
                lw=1.5,
                color=WARM,
                ls="--",
                label="Straight path at nominal temperature",
            )
        )
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.047, 0.861),
        ncol=len(legend),
        frameon=False,
        labelcolor=INK,
        fontsize=10,
        columnspacing=3.0,
    )


def gb1(folder):
    names = ["L9H-N", "T19H-N", "E17H-N"]
    runs = [r for r in records(folder, "summary") if r["control"] == "False"]
    refs = {
        (r["experiment"], r["assignment"]): r for r in records(folder, "validation")
    }
    traces = _read(folder, names)
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 8.5), sharex=True)
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.755, bottom=0.145, hspace=0.26, wspace=0.26
    )
    _header(
        fig,
        "GB1    /    Five heating scans on a second spectrometer",
        "Each segment shows a separate 64-pair acquisition in increment order. "
        "The gaps separate scans and do not represent elapsed time.",
    )
    for col, name in enumerate(names):
        axes[0, col].set_title(name, loc="left", fontsize=13, color=INK, pad=10)
        for j, run in enumerate(runs):
            key = run["experiment"], name
            ref, points = refs[key], traces[key]
            if not points:
                continue
            x = np.linspace(j - 0.41, j + 0.41, len(points))
            for i, axis in enumerate(axes[:, col]):
                _curve(axis, x, points, i)
                if i < 2:
                    field = ("ref_h", "ref_n")[i]
                    _reference(axis, x[0], ref[field + "_start"])
                    if ref[field]:
                        _reference(axis, x[-1], ref[field])
        axis = axes[-1, col]
        axis.set_xticks(
            range(len(runs)),
            [f"{float(r['start_c']):g}–{float(r['hot_c']):g}" for r in runs],
        )
        axis.set_xlabel("Heating interval  /  °C", fontsize=10, color=MUTED, labelpad=8)
    _format(axes)
    fig.text(
        0.055,
        0.027,
        "Height is relative to each scan’s receiver noise. "
        "The 50 °C list omits E17H-N. Only its starting reference is shown for the final scan.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(folder / "examples.png", dpi=155, facecolor="white")
    plt.close(fig)


def eth(folder):
    examples = [
        ("GB3/25_to_45_unstable_128_t1_points", "T49N-H", "Exponential heating"),
        ("GB3/linear_25_to_37.7_N128_slow.fid", "F52N-H", "Linear heating"),
        ("PDZ/PDZ_unstable_25_to_37.7_to_25_N128", "N62N-H", "Heating and cooling"),
    ]
    traces = _read(folder, [e[1] for e in examples])
    peaks = {(r["experiment"], r["assignment"]): r for r in records(folder, "peaks")}
    refs = records(folder, "validation")
    increments = records(folder, "increments")
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 8.5), sharex="col")
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.75, bottom=0.13, hspace=0.26, wspace=0.26
    )
    _header(
        fig,
        "GB3 and PDZ    /    Motion inside a single acquisition",
        "Positions use the measured reference frame. Gold diamonds show independent "
        "list positions at the nearest nominal heating increments.",
        chord=True,
    )
    for col, (name, assignment, kind) in enumerate(examples):
        key = name, assignment
        peak, points = peaks[key], traces[key]
        g = np.array(
            [float(r["fraction"]) for r in increments if r["experiment"] == name]
        )
        x = np.arange(len(points))
        temp = np.array([float(p["nominal_c"]) for p in points])
        labels = [r for r in refs if (r["experiment"], r["assignment"]) == key]
        axes[0, col].set_title(
            f"{name.split('/')[0]}   ·   {assignment}   /   {kind}",
            loc="left",
            fontsize=11,
            color=INK,
            pad=10,
        )
        for i, axis in enumerate(axes[:, col]):
            _curve(axis, x, points, i)
            if i < 2:
                field = ("h", "n")[i]
                chord = float(peak[field + "_start"]) + g * float(
                    peak["delta_" + field]
                )
                axis.plot(x, chord, lw=1.3, color=WARM, ls="--")
                _reference(axis, 0, labels[0][f"ref_{field}_start"])
                for ref in labels:
                    if ref[f"ref_{field}"]:
                        target = float(ref["target_c"])
                        j = np.argmin(abs(temp[: g.argmax() + 1] - target))
                        if target == temp.max() and g[-1] == g.max():
                            j = len(g) - 1
                        _reference(axis, j, ref[f"ref_{field}"])
            for j, p in enumerate(points):
                if p["measured"] == "False":
                    axis.axvspan(j - 0.5, j + 0.5, color="#e5ebee", lw=0, zorder=-1)
            axis.set_xticks([0, 32, 64, 96, 127])
        axes[-1, col].set_xlabel(
            "Acquisition increment", fontsize=10, color=MUTED, labelpad=8
        )
    _format(axes)
    fig.text(
        0.055,
        0.025,
        "The shaded band shows sensitivity to omitted pairs. "
        "Gray stripes mark gaps. Peak height includes indirect relaxation.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(folder / "examples.png", dpi=155, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gb1", type=Path, default=Path("learning/gb1"))
    parser.add_argument("--eth", type=Path, default=Path("learning/paths"))
    args = parser.parse_args()
    gb1(args.gb1)
    eth(args.eth)


if __name__ == "__main__":
    main()
