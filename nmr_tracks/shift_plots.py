"""Make per-spectrum shift scatter plots, vector PDFs and an offline gallery."""

import argparse
import base64
import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from .shifts import MODES, RMS_LIMIT, comparisons, confidence_option

INK = "#162c39"
MUTED = "#496174"
NUCLEI = (("n", "¹⁵N"), ("h", "¹H"))


def scan_title(row, *, full_cycle=False):
    """Identify the two endpoints without assigning an unknown temperature."""
    start, hot = row["start_c"], row["hot_c"]
    if start is None or hot is None:
        span = "Start → hot" if row["profile"] == "cycle" else "Start → end"
        if row["profile"] == "cycle" and full_cycle:
            span += " → return"
    elif row["control"] in (True, "True"):
        span = f"{hot:g} °C stable control  ·  zero GT shift"
    else:
        span = f"{start:g} → {hot:g} °C"
        if row["profile"] == "cycle":
            span += "  ·  heating and cooling" if full_cycle else "  ·  heating leg"
    name = row["experiment"].replace("/", "  /  ")
    return f"{name}     {span}"


def _header(fig, row):
    fig.text(
        0.5,
        0.965,
        scan_title(row),
        ha="center",
        va="center",
        fontsize=15,
        color=INK,
        weight="bold",
    )
    counts = (
        f"Eligible GT  {row['eligible_gt']}     |     Predictions  {row['predictions']}"
        f"     |     Matched  {row['matched']}     |     Unmatched GT  {row['unmatched_gt']}"
        f"     |     Unmatched predictions  {row['unmatched_predictions']}"
    )
    fig.text(0.5, 0.922, counts, ha="center", va="center", fontsize=12.4, color=INK)
    if row["mode"] == "filtered":
        ends = "Start/hot" if row["profile"] == "cycle" else "Start/end"
        rule = f"Confidence > {row['confidence_threshold']:g}     |     {ends} RMS ≤ {RMS_LIMIT:g} px"
        if row.get("min_bend_hz"):
            rule += f"     |     Bend ≥ {row['min_bend_hz']:g} Hz"
    else:
        rule = "All scores     |     Matched at the start only"
    exclusions = (
        f"GT missing labels  {row['missing_labels']}"
        f"     |     Outside spectral window  {row['outside_window']}"
    )
    fig.text(
        0.5,
        0.885,
        f"{rule}     |     {exclusions}",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )


def _panel(axis, key, nucleus, summary, points):
    x = np.array([p[f"gt_{key}_hz"] for p in points])
    y = np.array([p[f"predicted_{key}_hz"] for p in points])
    values = np.r_[x, y, 0.0]
    margin = max(0.25, 0.085 * np.ptp(values))
    limits = (values.min() - margin, values.max() + margin)
    axis.set(xlim=limits, ylim=limits, aspect="equal")
    for ticks in (axis.xaxis, axis.yaxis):
        ticks.set_major_locator(MaxNLocator(6))
    axis.set_axisbelow(True)
    axis.grid(color="#e1e6e9", linewidth=0.7)
    axis.axvline(0, color="#bcc6cc", lw=0.8, zorder=1)
    axis.axhline(0, color="#bcc6cc", lw=0.8, zorder=1)
    axis.plot(limits, limits, color="#747e84", lw=1.25, ls="--", label="y = x")
    axis.scatter(
        x, y, s=40, facecolor="#ff902ac9", edgecolor="#ee7411", lw=0.85, zorder=3
    )
    axis.legend(
        loc="best",
        fontsize=10.5,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#ccd5da",
        labelcolor=INK,
    )
    if not len(points):
        axis.text(0.5, 0.65, "No matched peaks", transform=axis.transAxes, ha="center")
    for spine in axis.spines.values():
        spine.set_color("#536674")
    axis.tick_params(labelsize=10.5, colors=INK)
    axis.set_xlabel(f"GT {nucleus} shift (Hz)", fontsize=12, color=INK, labelpad=5)
    axis.set_ylabel(
        f"Predicted {nucleus} shift (Hz)", fontsize=12, color=INK, labelpad=6
    )
    mae, r = summary[f"{key}_mae_hz"], summary[f"{key}_pearson_r"]
    error = f"MAE {mae:.2f} Hz" if mae is not None else "MAE unavailable"
    correlation = f"Pearson r = {r:.3f}" if r is not None else "Pearson r undefined"
    axis.set_title(
        f"{nucleus}   |   {error}   |   {correlation}", fontsize=13.1, color=INK, pad=9
    )


def figure(summary, points):
    """Make two square panels with identical x and y limits in each."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.6), dpi=150)
    fig.subplots_adjust(left=0.061, right=0.977, top=0.807, bottom=0.104, wspace=0.20)
    _header(fig, summary)
    for axis, (key, nucleus) in zip(axes, NUCLEI, strict=True):
        _panel(axis, key, nucleus, summary, points)
    return fig


def _targets(fig, points):
    """Store normalized marker locations for the gallery's peak inspection."""
    targets = []
    for axis, (key, _) in zip(fig.axes, NUCLEI, strict=True):
        xy = [(p[f"gt_{key}_hz"], p[f"predicted_{key}_hz"]) for p in points]
        if len(xy):
            transform = axis.transData - fig.transFigure
            for i, (x, y) in enumerate(transform.transform(xy)):
                targets.append([i, round(x, 6), round(1 - y, 6)])
    return targets


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(comparisons, out):
    out.mkdir(exist_ok=True, parents=True)
    summaries, matches, axes, gallery = [], [], [], []
    for mode in MODES:
        pdf_name = "shifts.pdf" if mode == "filtered" else "start_only.pdf"
        metadata = dict(Title=f"Peak shifts by spectrum ({mode})", CreationDate=None)
        with PdfPages(out / pdf_name, metadata=metadata) as pdf:
            for summary, points, grid in comparisons:
                if summary["mode"] != mode:
                    continue
                name = summary["experiment"]
                folder = out if mode == "filtered" else out / mode
                image = folder / f"{name}.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                fig = figure(summary, points)
                fig.savefig(image)
                targets = _targets(fig, points)
                pdf.savefig(fig)
                plt.close(fig)
                if mode == "filtered":
                    axes.append(dict(experiment=name, **asdict(grid)))
                row = dict(
                    **summary,
                    png=image.relative_to(out).as_posix(),
                    pdf=pdf_name,
                    page=pdf.get_pagecount(),
                )
                summaries.append(row)
                matches.extend(points)
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                gallery.append(
                    dict(**row, targets=targets, points=points, image=encoded)
                )
    _write(out / "axes.csv", axes)
    _write(out / "summary.csv", summaries)
    _write(out / "matches.csv", matches)
    template = Path(__file__).with_name("shift_gallery.html").read_text()
    template = template.replace(
        "__SCORE__", f"{summaries[0]['confidence_threshold']:g}"
    )
    data = json.dumps(
        gallery, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (out / "index.html").write_text(
        template.replace("__SCANS__", data.replace("<", "\\u003c")), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    confidence_option(parser)
    parser.add_argument("--gb1", type=Path, default=Path("learning/gb1"))
    parser.add_argument("--eth", type=Path, default=Path("learning/paths"))
    parser.add_argument(
        "--axes", type=Path, help="Reuse a saved axes.csv instead of reading FT1 files"
    )
    parser.add_argument("--out", type=Path, default=Path("learning/shifts"))
    args = parser.parse_args()
    rows = list(comparisons(args.gb1, args.eth, args.axes, args.confidence))
    render(rows, args.out)


if __name__ == "__main__":
    main()
