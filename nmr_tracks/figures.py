"""Reproduce the static figures from the full ETH batch exports."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .evaluation import comparisons, records, write_evaluation
from .experiments import read_catalog, stable_lists
from .spectrum import Calibration, read_ft1

INK = "#133343"
MUTED = "#506C79"
TEAL = "#007973"
WARM = "#C45429"
GOLD = "#E8A22C"
GRID = "#D9E5E8"
HEAT = LinearSegmentedColormap.from_list(
    "signal", ["#0D2B40", "#10546A", "#14838A", "#63BFAB", "#E1EABD"]
)


PROFILES = [
    ("exponential", TEAL, "o", "Exponential"),
    ("linear", WARM, "s", "Linear"),
    ("cycle", "#5654A3", "D", "Cycle"),
]


def _style(axis):
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(colors=MUTED, length=0, pad=5, labelsize=9)
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)


def examples(folder):
    choices = [
        ("GB3/25_to_45_unstable_128_t1_points", "T49N-H", "Exponential heating"),
        ("GB3/linear_25_to_37.7_N128_slow.fid", "F52N-H", "Linear heating"),
        ("PDZ/PDZ_unstable_25_to_37.7_to_25_N128", "N62N-H", "Heating and cooling"),
    ]
    catalog = {e.name: e for e in read_catalog()}
    summaries = {r["experiment"]: r for r in records(folder, "summary")}
    tracks = {(r["experiment"], r["assignment"]): r for r in records(folder, "peaks")}
    show_cnn = any("cnn_h_start" in row for row in tracks.values())
    steps = records(folder, "increments")
    fig, panels = plt.subplots(
        3, 3, figsize=(14.5, 8.0), height_ratios=(1.65, 1.1, 0.8), sharex="col"
    )
    fig.subplots_adjust(
        top=0.79, left=0.079, right=0.978, bottom=0.135, hspace=0.22, wspace=0.27
    )
    fig.text(
        0.028,
        0.944,
        "CNN trajectories in measured spectra"
        if show_cnn
        else "Peak motion during a single HSQC acquisition",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.029,
        0.901,
        "The ¹H background shows the measured signal. The ¹⁵N path comes from its indirect phase.",
        color=MUTED,
        fontsize=11,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color=TEAL,
            lw=2,
            label="Refined" if show_cnn else "Fitted position",
        ),
        Line2D(
            [0], [0], color=GOLD, marker="D", markersize=6, ls="", label="Stable list"
        ),
        Line2D([0], [0], color=WARM, lw=2, label="Nominal temperature"),
    ]
    if show_cnn:
        handles.insert(
            0, Line2D([0], [0], color="#7652A2", ls="--", label="Direct CNN")
        )
    fig.legend(
        handles=handles,
        ncols=len(handles),
        loc="upper right",
        bbox_to_anchor=(0.986, 0.978),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        columnspacing=1.3,
        handlelength=1.6,
    )
    for col, (key, name, title) in enumerate(choices):
        hplot, nplot, temp = panels[:, col]
        exp = catalog[key]
        meta = summaries[key]
        track = tracks[key, name]
        g = np.array([float(r["fraction"]) for r in steps if r["experiment"] == key])
        index = np.arange(len(g))
        degree = exp.temperature(g)
        h = float(track["h_start"]) + g * float(track["delta_h"])
        n = float(track["n_start"]) + g * float(track["delta_n"])
        s = read_ft1(exp.path)
        cal = Calibration(float(meta["balance_ratio"]), float(meta["phase_rad"]))
        signal = abs(cal.apply(s.signal))
        axis = s.proton(np.arange(signal.shape[1]))
        mask = (axis > h.min() - 0.058) & (axis < h.max() + 0.058)
        edge = axis[mask]
        extent = (-0.5, len(g) - 0.5, edge[-1] - s.h_step / 2, edge[0] + s.h_step / 2)
        values = np.log1p(signal[:, mask].T)
        hplot.imshow(
            values,
            extent=extent,
            aspect="auto",
            cmap=HEAT,
            origin="upper",
            vmin=0.5,
            vmax=np.quantile(values, 0.995),
            interpolation="bilinear",
        )
        hplot.plot(index, h, color=INK, lw=3.0, alpha=0.52)
        hplot.plot(index, h, color="white", lw=1.55)
        nplot.plot(index, n, color=TEAL, lw=2.2)
        if show_cnn:
            for ax, axis, color in [(hplot, "h", "#E1BCFF"), (nplot, "n", "#7652A2")]:
                start = float(track[f"cnn_{axis}_start"])
                hot = float(track[f"cnn_{axis}_hot"])
                path = start + g * (hot - start)
                ax.plot(index, path, color=color, lw=1.45, ls=(0, (4, 3)))
        temp.plot(index, degree, color=WARM, lw=2.2)
        temp.fill_between(index, degree, exp.start, alpha=0.10, color=WARM)
        for t, points in stable_lists(exp).items():
            if name not in points:
                continue
            j = np.argmin(abs(degree[: g.argmax() + 1] - t))
            h_ref, n_ref = points[name]
            for ax, y in [(hplot, h_ref), (nplot, n_ref)]:
                ax.scatter(
                    j,
                    y,
                    s=31,
                    c=GOLD,
                    edgecolor="white",
                    lw=0.9,
                    marker="D",
                    clip_on=False,
                    zorder=5,
                )
        for ax in panels[:, col]:
            _style(ax)
            ax.set_xlim(-0.5, len(g) - 0.5)
            ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
        hplot.grid(False)
        hplot.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        nplot.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        nplot.margins(y=0.16)
        temp.set_ylim(exp.start - 0.5, exp.hot + 0.5)
        temp.set_yticks([exp.start, exp.hot])
        temp.set_xticks([0, 32, 64, 96, 127])
        temp.set_xlabel("Complex increment", color=MUTED, fontsize=10, labelpad=7)
        hplot.set_title(
            title, loc="left", weight="bold", fontsize=13, color=INK, pad=12
        )
        hplot.set_title(
            f"{exp.protein}  ·  {name}", loc="right", color=MUTED, fontsize=10, pad=12
        )
    for ax, label in zip(panels[:, 0], ["¹H  (ppm)", "¹⁵N  (ppm)", "Nominal °C"]):
        ax.set_ylabel(label, fontsize=11, color=INK, labelpad=10)
    fig.text(
        0.029,
        0.033,
        "Solid lines show refined shifts. Dashed lines show the CNN predictions before refinement. Diamonds mark independent stable lists."
        if show_cnn
        else "White lines trace the ¹H fit. Diamonds are placed at the nearest heating increment. The model assumes reversible shifts on cooling.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(folder / "examples.png", dpi=150)
    plt.close(fig)


def performance(folder):
    data = records(folder, "summary")
    moving = np.array([float(row["moving_score"]) for row in data]) * 100
    fixed = np.array([float(row["stationary_score"]) for row in data]) * 100
    h_only = np.array([float(row["h_only_score"]) for row in data]) * 100
    control = np.array([row["control"] == "True" for row in data])
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 5.9), gridspec_kw={"width_ratios": [1.05, 1]}
    )
    fig.subplots_adjust(top=0.735, left=0.08, right=0.965, bottom=0.21, wspace=0.32)
    fig.text(
        0.033,
        0.913,
        "Do moving peaks predict unseen increments?",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.034,
        0.85,
        "Each point is one acquisition. Five refits per model predict every complex increment once.",
        color=MUTED,
        fontsize=11,
    )
    a, b = axes
    for ax in axes:
        _style(ax)
        ax.tick_params(labelsize=10)
    a.plot([54, 100], [54, 100], color="#849CA3", ls=(0, (4, 4)), lw=1.2)
    a.text(
        68,
        66,
        "Equal prediction",
        ha="left",
        va="top",
        rotation=30,
        color=MUTED,
        fontsize=9,
    )
    shapes = [*PROFILES, ("control", MUTED, "^", "Stable control")]
    for kind, color, marker, label in shapes:
        keep = (
            control
            if kind == "control"
            else (~control & np.array([r["profile"] == kind for r in data]))
        )
        a.scatter(
            fixed[keep],
            moving[keep],
            label=label,
            c=color,
            s=62,
            marker=marker,
            edgecolor="white",
            lw=0.8,
            zorder=3,
        )
    a.set(
        xlim=(54, 101),
        ylim=(54, 101),
        xticks=[60, 70, 80, 90, 100],
        yticks=[60, 70, 80, 90, 100],
    )
    a.set_xlabel("Fixed peak positions  (%)", color=INK, labelpad=9)
    a.set_ylabel("Moving peak positions  (%)", color=INK, labelpad=8)
    a.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    a.set_title(
        "Held-out signal energy explained",
        loc="left",
        color=INK,
        fontsize=13,
        weight="bold",
        pad=16,
    )
    groups = ["Exponential", "Linear", "Cycle", "Stable control"]
    b.set_title(
        "Added gain from allowing ¹⁵N to move",
        loc="left",
        color=INK,
        fontsize=13,
        weight="bold",
        pad=16,
    )
    for i, (kind, color, marker, _) in enumerate(shapes):
        keep = (
            control
            if kind == "control"
            else (~control & np.array([r["profile"] == kind for r in data]))
        )
        gain = moving[keep] - h_only[keep]
        spread = np.linspace(-0.28, 0.28, len(gain))
        b.scatter(
            gain,
            i + spread,
            color=color,
            marker=marker,
            s=51,
            edgecolor="white",
            lw=0.7,
            zorder=2,
        )
    b.axvline(0, color="#849CA3", ls="--", lw=1)
    b.set(
        ylim=(3.55, -0.55),
        xlim=(-0.55, 3.05),
        yticks=range(4),
        yticklabels=groups,
        xticks=[-0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3],
    )
    b.set_xlabel("Percentage points over the ¹H-only model", color=INK, labelpad=9)
    b.grid(False)
    b.grid(axis="x", color=GRID, lw=0.8)
    delta = moving - h_only
    fig.text(
        0.034,
        0.055,
        f"Ramps and cycles averaged {moving[~control].mean():.1f}% with both axes moving, {h_only[~control].mean():.1f}% with ¹H only and {fixed[~control].mean():.1f}% fixed. Stable controls gained {delta[control].mean():.2f} points from ¹⁵N motion.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(folder / "validation.png", dpi=150)
    plt.close(fig)


def displacements(folder):
    """Compare motion among peaks after subtracting the median in each scan."""
    data = [
        (r["profile"], d)
        for r, _, _, d in comparisons(folder)
        if r["control"] == "False"
    ]
    changes = np.vstack([d for _, d in data])
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.7))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20, top=0.76, wspace=0.12)
    fig.text(
        0.033,
        0.914,
        "Do the fits recover differences between peaks?",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.034,
        0.85,
        f"Each point is a matched assignment from one of {len(data)} changing-temperature scans. The diagonal marks exact agreement.",
        color=MUTED,
        fontsize=11,
    )
    for i, (axis, nucleus) in enumerate(zip(axes, ["¹H", "¹⁵N"])):
        _style(axis)
        x, y = changes[:, i], changes[:, i + 2]
        limit = max(abs(x).max(), abs(y).max()) * 1.08
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        for kind, color, marker, label in PROFILES:
            rows = np.vstack([d for profile, d in data if profile == kind])
            axis.scatter(
                rows[:, i],
                rows[:, i + 2],
                s=13,
                alpha=0.5,
                c=color,
                marker=marker,
                edgecolor="none",
                label=label,
                zorder=3,
            )
        axis.plot(
            [-limit, limit],
            [-limit, limit],
            ls=(0, (4, 4)),
            color="#6c8590",
            lw=1.1,
            zorder=2,
        )
        axis.grid(axis="x", color=GRID, lw=0.8)
        for ticks in [axis.xaxis, axis.yaxis]:
            ticks.set_major_locator(MaxNLocator(6))
        axis.set_xlabel("Change in stable lists  (ppm)", labelpad=9, color=INK)
        axis.set_ylabel("Fitted change  (ppm)", labelpad=8, color=INK)
        axis.set_title(
            nucleus + " displacement",
            loc="left",
            weight="bold",
            fontsize=13,
            color=INK,
            pad=14,
        )
        axis.set_title(
            f"Pearson r = {np.corrcoef(x, y)[0, 1]:.3f}",
            loc="right",
            color=MUTED,
            fontsize=11,
            pad=14,
        )
    axes[0].legend(
        frameon=False, loc="lower right", fontsize=9, labelcolor=INK, markerscale=1.6
    )
    fig.text(
        0.034,
        0.055,
        f"All {len(changes):,} matched pairs are shown. Each scan’s median change was subtracted separately from the fits and from the lists.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(folder / "displacements.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path("results")
    write_evaluation(folder)
    examples(folder)
    performance(folder)
    displacements(folder)
