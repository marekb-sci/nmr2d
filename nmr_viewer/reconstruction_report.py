"""Compare the saved NMRPipe fits with the supplied processed acquisitions."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from nmr_tracks.artifacts import read_csv
from nmr_tracks.experiments import read_catalog
from nmr_tracks.spectrum import read_ft1

INK = "#143044"
MUTED = "#496273"
TEAL = "#007d78"
GOLD = "#b74b13"
COLORS = (TEAL, "#7554b3", GOLD, "#2864be")


def original_file(folder):
    """Choose one full-width, uncorrected reference for each catalog entry."""
    path = folder / f"{folder.name}.ft2"
    if not path.is_file():
        (path,) = [
            p
            for p in folder.glob("*.ft2")
            if not p.name.startswith((".", "test"))
            and "corrected" not in p.name
            and "halfDW" not in p.name
        ]
    return path


def read_plane(path):
    """Return a real FT2 as nitrogen rows and proton columns in native order."""
    data = np.fromfile(path, dtype="<f4")
    if len(data) < 512 or data[9] != 2 or data[106] != 1 or data[220] != 1:
        raise ValueError(f"Expected a real 2D spectrum at {path}")
    plane = data[512:].reshape(int(data[219]), int(data[99]))
    return plane.T if data[221] else plane


def example_track(folder):
    """Prefer a large geometric bend with support from a strong, named line."""
    rows = read_csv(folder / "trajectories.csv")
    groups = [list(items) for _, items in groupby(rows, key=lambda r: r["track"])]
    candidates = [g for g in groups if g[0]["assignment"]] or groups
    if not candidates:
        raise ValueError(f"No trajectories in {folder}")
    heights = [
        np.median([float(r["height_noise_units"]) for r in group])
        for group in candidates
    ]
    cutoff = np.median(heights)
    bright = [
        g for g, height in zip(candidates, heights, strict=True) if height >= cutoff
    ]
    return max(bright, key=lambda g: float(g[0]["bend_rms_hz"]))


def keypoints(folder):
    """Use saved frames at the start, halfway through heating, hot and end."""
    frames = read_csv(folder / "frames.csv")
    hot = next(i for i, f in enumerate(frames) if f["hot"] == "True")
    available = [i for i in range(hot + 1) if frames[i]["ft2"]]
    mid = min(available, key=lambda i: abs(float(frames[i]["fraction"]) - 0.5))
    return {i: frames[i] for i in sorted({0, mid, hot, len(frames) - 1})}


def list_position(path, track):
    for line in path.read_text(encoding="utf-8").splitlines()[2:]:
        _, n, h, note, *_ = line.split()
        if note == f"track={track}":
            return float(h), float(n)
    raise ValueError(f"Missing track {track} in {path}")


def style(axis, title):
    axis.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=12)
    axis.tick_params(labelsize=9, length=3, colors=MUTED)
    for edge in axis.spines.values():
        edge.set_color("#cddbe0")
    axis.grid(color="#e7edf0", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
    axis.ticklabel_format(useOffset=False)


def page(folder, exp, summary, number):
    s = read_ft1(exp.path, carriers=exp.carriers)
    band = slice(s.h_offset, s.h_offset + s.signal.shape[1])
    source = original_file(exp.path)
    measured = read_plane(source)[:, band]
    fitted = read_plane(folder / "reconstructed.ft2")[:, band]
    corr = np.corrcoef(measured.ravel(), fitted.ravel())[0, 1]
    y = s.nitrogen((0.5 - np.arange(len(fitted)) / len(fitted)) * len(s.signal))
    x = s.proton(np.arange(fitted.shape[1]))
    curve = example_track(folder)
    first = curve[0]
    h, n, height = np.array(
        [
            [float(r[key]) for r in curve]
            for key in ("h_ppm", "n_ppm", "height_noise_units")
        ]
    )
    track = first["track"]
    name = first["assignment"] or "Unnamed"
    bend = float(first["bend_rms_hz"])
    fig = plt.figure(figsize=(16, 8.5), facecolor="white")
    fig.text(0.06, 0.933, exp.name, fontsize=19, weight="bold", color=INK)
    fig.text(0.955, 0.935, f"{number:02d}", ha="right", fontsize=14, color=MUTED)
    if exp.control:
        protocol = f"Stable at {exp.start:g} °C"
    elif exp.profile == "cycle":
        protocol = f"{exp.start:g} → {exp.hot:g} → {exp.start:g} °C"
    else:
        protocol = f"{exp.start:g} → {exp.hot:g} °C"
    subtitle = (
        f"{protocol}    /    {len(curve)} increments    /    {summary['tracks']} tracks"
        f"    /    Confidence > {summary['confidence']}    /    Spectral Pearson r = {corr:.4f}"
    )
    fig.text(0.06, 0.886, subtitle, color=MUTED, fontsize=12)

    levels = measured.max() * np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    for left, title, plane, color in [
        (0.06, "Measured acquisition", measured, INK),
        (0.366, "Reconstructed acquisition", fitted, TEAL),
    ]:
        axis = fig.add_axes([left, 0.196, 0.272, 0.60])
        style(axis, title)
        axis.contour(x, y, plane, levels, colors=color, linewidths=0.75)
        axis.scatter(
            h.mean(), n.mean(), s=250, edgecolor=GOLD, facecolor="none", lw=1.5
        )
        axis.set(xlabel="¹H  (ppm)", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        if plane is measured:
            axis.set_ylabel("¹⁵N  (ppm)")

    detail = fig.add_axes([0.713, 0.467, 0.242, 0.329])
    style(detail, f"{name}   ·   Track {track}   ·   Bend {bend:.2f} Hz")
    detail.plot(h, n, color=INK, lw=1.9)
    detail.set(xlabel="¹H  (ppm)", ylabel="¹⁵N  (ppm)")
    detail.set_xlim(h.max() + 0.026, h.min() - 0.026)
    detail.set_ylim(n.max() + 0.24, n.min() - 0.24)
    amplitude = fig.add_axes([0.713, 0.196, 0.242, 0.135])
    style(amplitude, "Apparent peak height")
    amplitude.plot(height, color=INK, lw=1.8)
    amplitude.set(xlabel="Acquisition increment", ylabel="Noise units")
    amplitude.set_ylim(0, 1.12 * height.max())
    amplitude.set_xlim(-1, len(height))
    points = keypoints(folder)
    # Retain a margin of at least one pixel beyond the detailed view.
    cols = (x > h.min() - 0.04) & (x < h.max() + 0.04)
    rows = (y > n.min() - 0.3) & (y < n.max() + 0.3)
    for color, (j, frame) in zip(COLORS, points.items()):
        pos = list_position(folder / frame["peak_list"], track)
        if not np.allclose(pos, [h[j], n[j]], atol=5.1e-9, rtol=0):
            raise ValueError(
                f"Inconsistent coordinates in {folder / frame['peak_list']}"
            )
        snapshot = read_plane(folder / frame["ft2"])[:, band]
        row, col = np.argmin(abs(y - pos[1])), np.argmin(abs(x - pos[0]))
        level = 0.6 * snapshot[row, col]
        detail.contour(
            x[cols],
            y[rows],
            snapshot[np.ix_(rows, cols)],
            [level],
            colors=color,
            linewidths=1,
            alpha=0.72,
        )
        detail.scatter(
            *pos, color=color, s=48, edgecolor="white", zorder=4, label=f"t{j:03d}"
        )
        amplitude.scatter(j, height[j], color=color, s=48, edgecolor="white", zorder=4)
    detail.legend(
        loc="upper left",
        ncol=len(points),
        frameon=True,
        edgecolor="none",
        framealpha=0.94,
        handletextpad=0.2,
        borderaxespad=0.1,
        columnspacing=0.6,
        fontsize=9,
    )
    fig.text(
        0.06,
        0.073,
        "Both maps show 5–80% of the measured maximum. The ring marks the largest bend among named tracks in the upper half by median height.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.06,
        0.043,
        "At right, dots come from Sparky lists and colors identify saved increments. Each model snapshot is contoured at 60% of the local value.",
        fontsize=10,
        color=MUTED,
    )
    info = dict(
        page=number,
        experiment=exp.name,
        reference=str(source),
        fitted=summary["ft2"],
        reference_r=corr,
        example_track=track,
        assignment=first["assignment"],
        bend_rms_hz=bend,
        frames=" ".join(f"t{i:03d}" for i in points),
    )
    return fig, info


def report(root):
    experiments = {e.name: e for e in read_catalog("gb1.csv") + read_catalog()}
    table = []
    with PdfPages(
        root / "comparison.pdf", metadata={"Title": "HSQC reconstruction checks"}
    ) as pdf:
        for i, summary in enumerate(read_csv(root / "summary.csv"), 1):
            name = summary["experiment"]
            fig, row = page(root / name, experiments[name], summary, i)
            pdf.savefig(fig)
            plt.close(fig)
            table.append(row)
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"Compared {len(table)} fitted spectra in {root.resolve()}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/reconstructed"))
    report(cli.parse_args().root)
