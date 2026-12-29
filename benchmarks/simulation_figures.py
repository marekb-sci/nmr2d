"""Compare measured and synthetic FT1 and FT2 spectra on identical axes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

from benchmarks import generate, trajectories
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import output_directory, read_csv
from nmr_tracks.experiments import stable_path

EXAMPLES = {
    "GB3/25_to_45_unstable_128_t1_points": "25 → 45 °C · 128 pairs",
    "PDZ/PDZ_unstable_25_to_37.7_to_25_N64": "25 → 37.7 → 25 °C · 64 pairs",
    "GB1/gNhsqc_45stC_unstable.fid": "40 → 45 °C · 64 pairs",
}


def spectra(seed, reference_lists=False, reference_spectra=False):
    settings = {e.name: (e, p) for e, p in generate.catalog()}
    controls = {(e.protein, e.start): e.path for e, _ in settings.values() if e.control}
    for name in EXAMPLES:
        e, p = settings[name]
        measured = read_ft1(e.path, p.mode, (-8, 18), carriers=e.carriers)
        new = generate.simulate(p, seed)
        old = trajectories.simulate(
            p.profile, p.pairs, seed, crowded=True, delay=p.delay, amplitude="variable"
        )
        examples = [measured, new.spectrum]
        if reference_lists or reference_spectra:
            path = stable_path(e, p.start_c)
            anchored = generate.simulate(p, seed, reference_list=path)
            examples.append(anchored.spectrum)
            if reference_spectra:
                conditioned = generate.simulate(
                    p,
                    seed,
                    reference_list=path,
                    reference_ft1=controls[e.protein, e.start],
                )
                examples.append(conditioned.spectrum)
        yield p.protein, EXAMPLES[name], [*examples, old.spectrum]


def compare(samples, out, *, transformed):
    count = len(samples[0][-1])
    fig, axes = plt.subplots(3, count, figsize=(4 * count, 9.3), sharex=True)
    fig.subplots_adjust(
        left=0.08, right=0.985, bottom=0.125, top=0.87, wspace=0.09, hspace=0.29
    )
    color = "#182839"
    positive, negative = "#11668c", "#cf4d30"
    titles = ["Experimental", "Calibrated simulation", "Legacy simulation"]
    if count >= 4:
        titles.insert(2, "With starting list")
    if count == 5:
        titles.insert(3, "With list and stable FT1")
    title = (
        "Signed HSQC contours" if transformed else "Proton signal during acquisition"
    )
    fig.text(0.08, 0.955, title, fontsize=19, weight="bold", color=color)
    for i, (protein, caption, scans) in enumerate(samples):
        for j, s in enumerate(scans):
            ax = axes[i, j]
            n = len(s.signal)
            h = s.proton(np.arange(s.signal.shape[1]))
            use = (h >= 7) & (h <= 10)
            if transformed:
                # Normalize by the receiver SD of a windowed real FT channel.
                window = np.cos(np.linspace(0, np.pi / 2, n))
                window[0] *= 0.5
                plane = s.conventional(size=512)[:, use] / (
                    s.noise * np.linalg.norm(window)
                )
                nitrogen = s.nitrogen((256 - np.arange(512)) * n / 512)
                for sign, ink in [(1, positive), (-1, negative)]:
                    ax.contour(
                        h[use],
                        nitrogen,
                        sign * plane,
                        levels=7 * 2 ** np.arange(8),
                        colors=ink,
                        linewidths=0.65,
                    )
                ax.set_ylim(133, 101)
                ax.set_yticks([105, 110, 115, 120, 125, 130])
            else:
                half = s.h_step / 2
                edge = h[use]
                im = ax.imshow(
                    abs(s.signal[:, use]),
                    aspect="auto",
                    cmap="magma",
                    interpolation="nearest",
                    norm=AsinhNorm(linear_width=3, vmin=0, vmax=140),
                    extent=[edge[0] + half, edge[-1] - half, n - 0.5, -0.5],
                )
                ax.set_yticks([0, n // 4, n // 2, 3 * n // 4, n - 1])
            ax.set_xlim(10, 7)
            ax.set_xticks([10, 9, 8, 7])
            ax.tick_params(labelsize=9, colors=color, length=3)
            if j:
                ax.tick_params(left=False, labelleft=False)
            else:
                ax.set_ylabel("¹⁵N (ppm)" if transformed else "Pair index", color=color)
                ax.set_title(
                    f"{protein}   {caption}",
                    loc="left",
                    fontsize=10,
                    color=color,
                    pad=7,
                )
            if not i:
                fig.text(
                    ax.get_position().x0,
                    0.913,
                    titles[j],
                    fontsize=12,
                    weight="bold",
                    color=color,
                )
            for spine in ax.spines.values():
                spine.set_color("#acb9c3")
                spine.set_linewidth(0.6)
    fig.text(0.535, 0.072, "¹H (ppm)", ha="center", color=color)
    if transformed:
        handles = [
            Line2D([], [], color=c, label=t)
            for c, t in [(positive, "Positive"), (negative, "Negative")]
        ]
        fig.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.07, 0.009),
            ncol=2,
            frameon=False,
            fontsize=10,
        )
        fig.text(
            0.98,
            0.03,
            "First contour at 7 noise units, doubling at each level",
            ha="right",
            color=color,
            fontsize=10,
        )
    else:
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([0.54, 0.038, 0.44, 0.012]),
            orientation="horizontal",
            extend="max",
        )
        ticks = [0, 1, 3, 10, 30, 100]
        bar.set_ticks(ticks, labels=[str(x) for x in ticks])
        bar.ax.tick_params(labelsize=9)
        fig.text(
            0.08,
            0.037,
            "FT1 magnitude in noise units · inverse hyperbolic sine scale",
            color=color,
            fontsize=10,
        )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def solvent(samples, seed, out):
    """Compare the first acquired real channel with the same noise draw twice."""
    settings = {e.name: p for e, p in generate.catalog()}
    fig, axes = plt.subplots(1, len(samples), figsize=(12, 4))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.72, bottom=0.2, wspace=0.2)
    colors = ["#7a8997", "#152637", "#ce521c"]
    labels = ["Without early solvent signal", "Experimental", "Calibrated simulation"]
    for ax, name, (protein, caption, spectra) in zip(
        axes, EXAMPLES, samples, strict=True
    ):
        measured, calibrated = spectra[:2]
        before = generate.simulate(settings[name], seed, transient=False).spectrum
        for s, color in zip((before, measured, calibrated), colors, strict=True):
            h = s.proton(np.arange(s.signal.shape[1]))
            use = (h > 2.7) & (h < 5.9)
            trace = uniform_filter1d(s.signal[0].real, size=5)
            ax.plot(h[use], trace[use], color=color, lw=1.3)
        ax.set_xlim(5.9, 2.7)
        ax.set_title(f"{protein}   {caption}", loc="left", fontsize=10)
        ax.grid(color="#dde4e9", linewidth=0.5)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Real signal (noise units)")
    axes[1].set_xlabel("¹H (ppm)")
    fig.text(0.06, 0.91, "Solvent region in the first pair", fontsize=16, weight="bold")
    handles = [
        Line2D([], [], color=color, label=label)
        for color, label in zip(colors, labels, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.965),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def diagnostics(path, out):
    """Display between-protocol differences and within-protocol simulation spread."""
    data = read_csv(path)
    measured = [row for row in data if row["source"] == "measured"]
    colors = {"GB3": "#006ba6", "PDZ": "#bb4b14", "GB1": "#008467"}
    panels = {
        "rms": "Signal RMS (noise units)",
        "late_early": "Late / early signal RMS",
        "motion_ppb": "Collective proton motion (ppb)",
        "noise_q999": "Blank band, 99.9th percentile (noise units)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    fig.subplots_adjust(
        left=0.11, right=0.97, bottom=0.11, top=0.815, hspace=0.35, wspace=0.23
    )
    fig.text(0.055, 0.946, "Agreement across acquisitions", weight="bold", fontsize=18)
    fig.text(
        0.055,
        0.906,
        "Each point compares one measurement with the median of its "
        "simulations. Bars span the 10th to 90th percentiles.",
    )
    for ax, (metric, title) in zip(axes.flat, panels.items(), strict=True):
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=10)
        for r in measured:
            x = float(r[metric])
            rows = [s for s in data if s["experiment"] == r["experiment"]]
            old = [float(s[metric]) for s in rows if s["source"] == "legacy"]
            new = [float(s[metric]) for s in rows if s["source"] == "calibrated"]
            low, y, high = np.quantile(new, [0.1, 0.5, 0.9])
            color = colors[r["protein"]]
            ax.plot(x, np.median(old), "x", color="#6e7681", ms=5, alpha=0.7)
            ax.plot([x, x], [low, high], color=color, alpha=0.52, linewidth=1.2)
            ax.plot(
                x,
                y,
                "o",
                color=color,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.45,
            )
        low = min(ax.get_xlim()[0], ax.get_ylim()[0])
        high = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], "--", color="#738193", lw=1, zorder=0)
        ax.set(xlim=(low, high), ylim=(low, high))
        ax.grid(color="#dde4e9", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    handles = [
        Line2D([], [], marker="o", color=c, lw=0, label=f"Calibrated {p}")
        for p, c in colors.items()
    ]
    handles.append(
        Line2D([], [], marker="x", color="#6e7681", lw=0, label="Legacy median")
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.895),
        ncol=4,
        frameon=False,
        handletextpad=0.3,
    )
    fig.supxlabel("Measured", y=0.04, fontsize=12)
    fig.supylabel("Simulated", x=0.025, y=0.47, fontsize=12)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=347)
    cli.add_argument("--reference-lists", action="store_true")
    cli.add_argument("--reference-spectra", action="store_true")
    cli.add_argument("--fidelity", type=Path, help="scans.csv from benchmarks.fidelity")
    args = cli.parse_args(argv)
    output_directory(args.out)
    samples = list(spectra(args.seed, args.reference_lists, args.reference_spectra))
    compare(samples, args.out / "ft1.png", transformed=False)
    compare(samples, args.out / "ft2.png", transformed=True)
    solvent(samples, args.seed, args.out / "solvent.png")
    if args.fidelity:
        diagnostics(args.fidelity, args.out / "diagnostics.png")


if __name__ == "__main__":
    main()
