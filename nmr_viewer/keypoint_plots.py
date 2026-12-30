"""Export experimental peak maps on the measured spectrum of each acquisition."""

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from nmr_tracks.artifacts import write_csv
from nmr_viewer.shifts import MODES

from .shift_plots import scan_title

POINT_FIELDS = """
experiment mode confidence_threshold source assignment track matched neural_score
h_start n_start h_hot n_hot x_start y_start x_hot y_hot
""".split()
INK = "#162c39"
GREY = "#82878b"
UNLABELLED = "#007d78"
COLORS = {
    "gt": {True: "#08ab2d", False: "#101010"},
    "predictions": {True: "#a437ed", False: "#e2232c"},
}
DASH = (0, (3, 1.7))
TITLES = ["GT keypoints", "Predicted keypoints", "Overlay"]


def _draw(axis, view, kind, overlay=False, *, lists=True, cycle=False):
    predicted = kind == "predictions"
    style = DASH if predicted else "-"
    for matched, color in COLORS[kind].items():
        rows = [r for r in view[kind] if r["matched"] == matched]
        if not rows:
            continue
        if not lists:
            color = UNLABELLED
        segments = np.array([r["xy"] for r in rows]).reshape(-1, 2, 2)
        curves = [r["path"] for r in rows] if predicted and "path" in rows[0] else None
        axis.add_collection(
            LineCollection(
                curves or segments,
                colors=color,
                linewidths=1.0,
                linestyles=style,
                zorder=2,
            )
        )
        # Concentric markers keep both sources visible on coincident peaks.
        boost = 1.6 if overlay and not predicted else 0
        if predicted and not matched:
            boost = -1.4
        for i, marker, size in [(0, "o", 6.4), (1, "s", 5.5)]:
            axis.plot(
                *segments[:, i].T,
                ls="none",
                marker=marker,
                markersize=size + boost,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=0.93,
                zorder=3,
            )
        if cycle and curves:
            axis.scatter(
                *np.array(curves)[:, -1].T, marker="D", s=10, color=color, zorder=4
            )


def _legend(fig, cycle, *, paths=False, lists=True):
    handles = []
    reference = "List" if paths else "GT"
    for name, kind in [(reference, "gt"), ("Prediction", "predictions")]:
        for matched, color in COLORS[kind].items():
            label = name + (" matched" if matched else " unmatched")
            if paths and kind == "predictions":
                label = "Named track" if matched else "Unnamed track"
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=1.8,
                    ls="-" if kind == "gt" else DASH,
                    label=label,
                )
            )
    if not lists:
        handles = [
            Line2D([0], [0], color=UNLABELLED, ls=DASH, label="Predicted trajectory")
        ]
    markers = [
        ("o", "t/T = 0  ·  start"),
        ("s", "t/T = 1  ·  hot" if cycle else "t/T = 1  ·  end"),
    ]
    if paths:
        markers = [("o", "Start"), ("s", "Hot" if cycle else "End")]
        if cycle:
            markers.append(("D", "After cooling"))
    for symbol, label in markers:
        handles.append(
            Line2D(
                [0],
                [0],
                color=INK,
                marker=symbol,
                ls="none",
                markersize=7,
                markerfacecolor=INK if symbol == "D" else "none",
                label=label,
            )
        )
    fig.legend(
        handles=handles,
        ncols=4,
        loc="center",
        bbox_to_anchor=(0.5, 0.073),
        fontsize=11,
        labelcolor=INK,
        frameon=True,
        edgecolor="#ccd5da",
        handlelength=2.3,
        columnspacing=2.2,
        borderpad=0.65,
    )


def _draw_starts(axis, comparison, overlay):
    """Draw single reference positions when a later coordinate is unavailable."""
    connected = {
        r["assignment"]
        for r in comparison.references
        if r["status"] in ("matched", "unmatched")
    }
    for matched, color in COLORS["gt"].items():
        points = [
            (a["h_ppm"], a["n_ppm"])
            for a in comparison.annotations
            if a["assignment"] not in connected
            and a["status"] != "outside_window"
            and (a["status"] == "paired") == matched
        ]
        if points:
            axis.plot(
                *np.array(points).T,
                ls="none",
                marker="o",
                markersize=8 if overlay else 6.4,
                markerfacecolor="none",
                markeredgecolor=color,
                zorder=3,
            )


def trajectory_figure(plane, tracks, comparison, lists):
    """Draw the measured spectrum with every fitted increment in ppm."""
    row = comparison.summary
    cycle = row["profile"] == "cycle"
    view = {
        "predictions": [
            dict(
                matched=bool(t["assignment"]),
                xy=[t["h_start"], t["n_start"], t["h_hot"], t["n_hot"]],
                path=np.column_stack((t["h"], t["n"])),
            )
            for t in tracks
        ],
        "gt": [
            dict(
                matched=ref["status"] == "matched",
                xy=[ref["ref_h_start"], ref["ref_n_start"], ref["ref_h"], ref["ref_n"]],
            )
            for ref in comparison.references
            if ref["status"] in ("matched", "unmatched")
        ],
    }
    reference = "Reference positions" if row["has_target"] else "Starting list"
    titles = (
        [reference, "Predicted trajectories", "Overlay"]
        if lists
        else ["Measured spectrum", "Predicted trajectories"]
    )
    fig = Figure(figsize=(6.4 * len(titles), 7.8), dpi=150, layout="none")
    axes = fig.subplots(1, len(titles), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.052 if lists else 0.075, right=0.985, bottom=0.21, top=0.81, wspace=0.06
    )
    title = scan_title(row, full_cycle=True)
    fig.text(0.5, 0.948, title, ha="center", color=INK, fontsize=16, weight="bold")
    counts = f"Predictions  {len(tracks)}"
    if lists:
        counts += f"     |     Named at start  {row['named']} / {row['listed']}"
        if row["has_target"]:
            counts += f"     |     Compared at target  {row['matched']} / {row['eligible_gt']}"
    counts += f"     |     Confidence > {row['confidence_threshold']:g}"
    if row["min_bend_hz"]:
        counts += f"     |     Bend ≥ {row['min_bend_hz']:g} Hz"
    fig.text(0.5, 0.9, counts, ha="center", fontsize=12, color=INK)
    floor = max(0.55, float(np.quantile(plane.signal, 0.965)))
    levels = floor * 1.85 ** np.arange(6)
    for i, (axis, title) in enumerate(zip(axes, titles, strict=True)):
        axis.contour(
            plane.h, plane.n, plane.signal, levels, colors=GREY, linewidths=0.57
        )
        if lists and i != 1:
            _draw(axis, view, "gt", overlay=i == 2)
            _draw_starts(axis, comparison, overlay=i == 2)
        if i > 0:
            _draw(axis, view, "predictions", overlay=i == 2, lists=lists, cycle=cycle)
        axis.set(xlim=(plane.h[0], plane.h[-1]), ylim=(plane.n[0], plane.n[-1]))
        axis.set_xlabel("¹H  (ppm)", fontsize=12, color=INK)
        axis.set_title(title, fontsize=14, color=INK, pad=9)
        axis.tick_params(labelsize=11, colors=INK)
        axis.ticklabel_format(useOffset=False)
    axes[0].set_ylabel("¹⁵N  (ppm)", fontsize=12, color=INK)
    _legend(fig, cycle, paths=True, lists=lists)
    return fig


def figure(scene, mode):
    """Plot all GT and all retained predictions, even when no partner exists."""
    view = scene["views"][mode]
    r = view["summary"]
    cycle = r["profile"] == "cycle"
    rule = (
        "Retrospective matching at both ends"
        if mode == "retrospective"
        else "Frozen starting assignments"
    )
    fig = Figure(figsize=(19.2, 7.8), dpi=150, layout="none")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.044, right=0.986, bottom=0.215, top=0.815, wspace=0.054)
    fig.text(
        0.5,
        0.956,
        scan_title(r),
        ha="center",
        va="center",
        fontsize=16,
        color=INK,
        weight="bold",
    )
    counts = (
        f"GT  {r['eligible_gt']}     |     Predictions  {r['predictions']}     |     "
        f"Matched  {r['matched']}     |     Unmatched GT  {r['unmatched_gt']}     |     "
        f"Unmatched predictions  {r['unmatched_predictions']}     |     {rule}"
    )
    fig.text(0.5, 0.913, counts, ha="center", va="center", fontsize=12.4, color=INK)
    contours = [
        np.array(path).reshape(-1, 2) for level in scene["contours"] for path in level
    ]
    for i, (axis, title) in enumerate(zip(axes, TITLES, strict=True)):
        axis.add_collection(LineCollection(contours, colors=GREY, linewidths=0.56))
        if i != 1:
            _draw(axis, view, "gt", overlay=i == 2)
        if i != 0:
            _draw(axis, view, "predictions", overlay=i == 2)
        axis.set(
            xlim=(-3, 258),
            ylim=(-3, 258),
            xticks=range(0, 256, 50),
            yticks=range(0, 256, 50),
        )
        axis.set_xlabel(
            "f2  /  crop column (pixels)", fontsize=11.5, color=INK, labelpad=5
        )
        axis.set_title(title, fontsize=14, color=INK, pad=9)
        axis.tick_params(labelsize=11, colors=INK)
        for spine in axis.spines.values():
            spine.set_color("#536674")
    axes[0].set_ylabel("f1  /  crop row (pixels)", fontsize=11.5, color=INK, labelpad=6)
    _legend(fig, cycle)
    return fig


def _rows(view):
    summary = view["summary"]
    for kind in ("gt", "predictions"):
        for p in view[kind]:
            h0, n0, h1, n1 = p["ppm"]
            x0, y0, x1, y1 = p["xy"]
            yield dict(
                experiment=summary["experiment"],
                mode=summary["mode"],
                confidence_threshold=summary["confidence_threshold"],
                source=kind,
                assignment=p["assignment"],
                track=p["track"],
                matched=p["matched"],
                neural_score=p.get("neural_score"),
                h_start=h0,
                n_start=n0,
                h_hot=h1,
                n_hot=n1,
                x_start=x0,
                y_start=y0,
                x_hot=x1,
                y_hot=y1,
            )


def gallery(data, out):
    template = Path(__file__).with_name("keypoint_gallery.html").read_text()
    threshold = data[0]["views"]["retrospective"]["summary"]["confidence_threshold"]
    template = template.replace("__SCORE__", f"{threshold:g}")
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (out / "index.html").write_text(
        template.replace("__SCANS__", payload.replace("<", "\\u003c")), encoding="utf-8"
    )


def render(data, out):
    out.mkdir(exist_ok=True, parents=True)
    summaries, points = [], []
    for mode in MODES:
        pdf_name = "keypoints.pdf" if mode == "start_only" else "retrospective.pdf"
        meta = dict(Title=f"HSQC keypoints by spectrum ({mode})", CreationDate=None)
        with PdfPages(out / pdf_name, metadata=meta) as pdf:
            for scene in data:
                view = scene["views"][mode]
                folder = out if mode == "start_only" else out / mode
                image = folder / (scene["experiment"] + ".png")
                image.parent.mkdir(parents=True, exist_ok=True)
                fig = figure(scene, mode)
                fig.savefig(image)
                pdf.savefig(fig)
                view["summary"].update(
                    png=image.relative_to(out).as_posix(),
                    pdf=pdf_name,
                    page=pdf.get_pagecount(),
                )
                summaries.append(dict(**view["summary"], **scene["bounds"]))
                points.extend(_rows(view))
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "keypoints.csv", points, POINT_FIELDS)
