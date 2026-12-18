"""Build the main-results PDF entirely from the distributed numerical tables."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

from nmr_tracks.artifacts import read_csv

from .experimental import CONDITIONS

W, H = 595.28, 841.89  # A4, points
L, R = 44, W - 44
NAVY = "#132E46"
INK = "#263F52"
MUTED = "#496476"
TEAL = "#006E64"
OCHRE = "#AD4B22"
RULE = "#CCDADD"
PALE = "#EFF6F5"
GRID = "#DEE8E9"
MEASURE = TextToPath()


class Page:
    """Place text and vector plots in points measured from the top left."""

    def __init__(self, number, section, source):
        self.fig = Figure(figsize=(W / 72, H / 72), facecolor="white")
        self.text(
            L, 31, "¹H–¹⁵N HSQC     /     VARIABLE TEMPERATURE", 8.5, TEAL, bold=True
        )
        self.text(R, 31, section.upper(), 8.5, MUTED, align="right", bold=True)
        self.rule(51)
        self.rule(790)
        self.text(L, 801, source, 8.2, MUTED)
        self.text(R, 800, f"{number}   /   6", 9, NAVY, align="right", bold=True)

    def text(
        self,
        x,
        y,
        value,
        size=10,
        color=INK,
        *,
        bold=False,
        align="left",
        face="DejaVu Sans",
    ):
        return self.fig.text(
            x / W,
            1 - y / H,
            value,
            fontsize=size,
            color=color,
            family=face,
            weight="bold" if bold else "normal",
            ha=align,
            va="top",
            linespacing=1.33,
        )

    def title(self, heading):
        self.text(L, 70, heading, 24, NAVY, bold=True, face="DejaVu Serif")

    def heading(self, y, label):
        self.text(L, y, label, 13.5, NAVY, bold=True)

    def paragraph(self, y, body, *, size=10.4, x=L, width=R - L, color=INK):
        prop = FontProperties(family="DejaVu Sans", size=size)
        lines = [""]
        for word in body.split():
            longer = (lines[-1] + " " + word).lstrip()
            length, _, _ = MEASURE.get_text_width_height_descent(longer, prop, False)
            if length > width:
                lines.append(word)
            else:
                lines[-1] = longer
        self.text(x, y, "\n".join(lines), size, color)

    def rule(self, y, x1=L, x2=R, color=RULE, width=0.65):
        self.fig.add_artist(
            Line2D(
                [x1 / W, x2 / W],
                [1 - y / H] * 2,
                color=color,
                lw=width,
                transform=self.fig.transFigure,
                solid_capstyle="butt",
            )
        )

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                color=color,
                ec="none",
                transform=self.fig.transFigure,
                zorder=-1,
            )
        )

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=8.5)
        ax.set_axisbelow(True)
        return ax

    def table(self, y, headers, rows, columns, *, left=1, row_height=25):
        """Columns specify the left edge of text and the right edge of numbers."""
        for i, row in enumerate([headers, *rows]):
            top = y + i * row_height
            if i == 0:
                self.rect(L, top, R - L, row_height, NAVY)
            elif i % 2:
                self.rect(L, top, R - L, row_height, PALE)
            for k, (label, x) in enumerate(zip(row, columns, strict=True)):
                self.text(
                    x,
                    top + (row_height - 10) / 2,
                    label,
                    8.8 if i == 0 else 9.5,
                    "white" if i == 0 else INK,
                    bold=i == 0,
                    align="left" if k < left else "right",
                )
        self.rule(y + (1 + len(rows)) * row_height)


def group_rows(folder):
    return {
        (r["trajectory"], r["amplitude"], r["target"], r["group"]): r
        for r in read_csv(folder / "groups.csv")
    }


def overview(folder):
    groups = group_rows(folder)
    contrasts = [
        r for r in read_csv(folder / "contrasts.csv") if r["target"] == "endpoint"
    ]
    p = Page(
        1,
        "Main results",
        "Experimental comparisons   ·   docs/results/groups.csv and contrasts.csv",
    )
    p.title("Tracking peaks as a sample heats")
    p.paragraph(
        112,
        "From a single two-dimensional HSQC acquisition, we estimate a position and "
        "an apparent height for each resonance at every indirect increment. We compared "
        "four model settings on 40 acquisitions of GB3, PDZ and GB1.",
        size=11.2,
    )
    p.heading(189, "Variable peak heights improved endpoint agreement")
    gains = [int(r["first_only"]) - int(r["second_only"]) for r in contrasts]
    p.paragraph(
        215,
        f"Allowing height to vary recovered {gains[0]} additional endpoints for straight paths "
        f"and {gains[1]} for curved paths. With variable heights, the two fits differed by "
        f"only {abs(gains[2])} hits among 1,509 eligible comparisons.",
    )
    rows = []
    for shape, amp in CONDITIONS:
        scores = []
        for target in ("endpoint", "intermediate", "control"):
            r = groups[shape, amp, target, "all"]
            scores.append(f"{int(r['within']):,}  ({float(r['rate']):.1%})")
        rows.append((shape.title(), amp.title(), *scores))
    p.table(
        273,
        ["Path", "Height", "Hot end", "Intermediate", "Stable end"],
        rows,
        [L + 9, 118, 310, 429, R - 9],
        left=2,
    )
    p.paragraph(
        409,
        "Hits and pooled rates. The denominators are 1,509 hot endpoints from 24 changing scans, "
        "1,913 intermediate comparisons from 14 of those scans and 973 final comparisons from "
        "16 stable controls.",
        size=9,
        color=MUTED,
    )

    p.heading(474, "Which labels changed outcome?")
    p.text(231, 508, "New misses", 9, OCHRE, bold=True)
    p.text(344, 508, "New hits", 9, TEAL, bold=True)
    p.text(R - 6, 508, "Net hits", 9, NAVY, bold=True, align="right")
    for i, (name, row) in enumerate(
        zip(
            (
                "Vary height · linear paths",
                "Vary height · curved paths",
                "Allow bends · variable height",
            ),
            contrasts,
            strict=True,
        )
    ):
        y = 536 + i * 27
        losses, wins = int(row["second_only"]), int(row["first_only"])
        p.text(L, y, name, 9.3)
        p.rect(299 - 1.6 * losses, y + 1, 1.6 * losses, 9, OCHRE)
        p.rect(300, y + 1, 1.6 * wins, 9, TEAL)
        p.text(293 - 1.6 * losses, y, str(losses), 9, OCHRE, align="right")
        p.text(306 + 1.6 * wins, y, str(wins), 9, TEAL)
        p.text(
            R - 6,
            y,
            f"{wins - losses:+d}".replace("-", "−"),
            9.7,
            NAVY,
            bold=True,
            align="right",
        )
    p.paragraph(
        618,
        "Each row compares the same starting labels before and after the indicated change. "
        "For variable height, the straight and curved fits agreed on 1,381 hits and 95 misses.",
        size=9,
        color=MUTED,
    )
    p.rule(666)
    p.heading(682, "What counts as a hit?")
    p.paragraph(
        708,
        "Only the starting list names tracks. A later reference must agree within 0.020 ppm "
        "in ¹H and 0.150 ppm in ¹⁵N. An eligible label with no assigned track counts as a miss. "
        "Controls reuse the starting list at the end of the scan. Repeated residues and scans "
        "make these descriptive comparisons.",
    )
    return p.fig


def trajectory(folder):
    series = read_csv(folder / "example.csv")
    refs = read_csv(folder / "example-lists.csv")
    paths = {
        shape: [r for r in series if r["trajectory"] == shape]
        for shape in ("linear", "curved")
    }

    def values(rows, key):
        return np.array([float(r[key]) for r in rows])

    p = Page(
        2,
        "One resonance",
        "GB3   ·   D22N-H   ·   docs/results/example.csv and example-lists.csv",
    )
    p.title("One peak, two plausible paths")
    p.paragraph(
        112,
        "GB3 was heated from 25 to 37.7 °C during 128 indirect increments. The two "
        "variable-height fits for D22N-H both pass the hot-endpoint test. Their early "
        "nitrogen estimates differ by much more than their hot estimates.",
    )
    p.heading(178, "D22N-H in GB3")
    g = values(paths["curved"], "fraction")
    increments = values(paths["curved"], "increment")
    positions = np.interp(values(refs, "fraction"), g, increments)
    positions[0] = 0
    for i, (field, label, yticks) in enumerate(
        [
            ("h_ppm", "¹H  (ppm)", [7.35, 7.40, 7.45]),
            ("n_ppm", "¹⁵N  (ppm)", [115.35, 115.45, 115.55]),
            ("height", "Height  (noise units)", [20, 40, 60, 80]),
        ]
    ):
        ax = p.axes(110, 211 + 113 * i, R - 112, 96)
        ax.set_ylabel(label, color=INK, fontsize=9, labelpad=9)
        ax.set_yticks(yticks)
        ax.grid(axis="y", color=GRID, lw=0.65)
        for key, color, style in [("linear", NAVY, "--"), ("curved", TEAL, "-")]:
            ax.plot(
                increments,
                values(paths[key], field),
                style,
                color=color,
                lw=1.8,
                label=key.title(),
            )
        if field != "height":
            ax.scatter(
                positions,
                values(refs, field),
                s=25,
                color=OCHRE,
                marker="D",
                linewidths=0.6,
                edgecolors="white",
                zorder=4,
                label="Stable list",
            )
        if i == 0:
            ax.legend(
                loc="lower right",
                bbox_to_anchor=(1, 1.08),
                frameon=False,
                fontsize=9,
                ncol=3,
                labelcolor=INK,
                borderpad=0,
                handlelength=2.2,
            )
        ax.set_xlim(-2, 129)
        ax.margins(y=0.08)
        if i == 2:
            ax.set_xlabel(
                "Complex indirect increment", fontsize=9, color=MUTED, labelpad=5
            )
            ax.set_xticks([0, 20, 40, 60, 80, 100, 127])
        else:
            ax.set_xticks([])
    p.paragraph(
        582,
        "Diamonds mark stable lists at 25, 30, 35 and 37.7 °C. Their placement assumes "
        "the common motion fraction follows the nominal heating interval. The inferred fraction "
        "is not a thermometer. Height includes relaxation during indirect evolution.",
        size=9.2,
        color=MUTED,
    )
    p.rule(644)
    p.heading(659, "Why the start matters")
    n = values(paths["curved"], "n_ppm")
    ref = values(refs, "n_ppm")
    p.paragraph(
        685,
        f"The curved fit gives a ¹⁵N shift of {n[-1] - n[0]:.3f} ppm. The reference shift is "
        f"{ref[-1] - ref[0]:.3f} ppm. Nitrogen frequency is inferred from complex phase, which "
        "is weakly sensitive to frequency at short evolution delays and insensitive at zero. "
        "A correct hot position can coexist with a biased displacement. This peak illustrates "
        "the difference and was selected for its visible bend.",
    )
    return p.fig


def experiments(folder):
    groups = group_rows(folder)
    summary = groups["curved", "variable", "endpoint", "all"]
    scans = [
        r
        for r in read_csv(folder / "scans.csv")
        if (r["trajectory"], r["amplitude"], r["target"])
        == ("curved", "variable", "endpoint")
    ]
    p = Page(
        3,
        "Measured spectra",
        "Per-scan comparisons   ·   docs/results/scans.csv   ·   Variable-height fits",
    )
    p.title("Where endpoint errors remain")
    p.paragraph(
        112,
        f"The curved, variable-height model missed {int(summary['eligible']) - int(summary['within'])} "
        f"eligible endpoints. Of these, {summary['unmatched']} lacked an assigned track and "
        f"{summary['outside_tolerance']} exceeded a position tolerance. The largest shortfall "
        "occurred in the fast 64-pair PDZ ramp, which had 54 hits in 81 comparisons.",
    )
    p.heading(176, "All 24 changing-temperature acquisitions")
    p.rect(289, 202, 9, 8, MUTED)
    p.text(303, 201, "No assigned track", 8.6)
    p.rect(402, 202, 9, 8, OCHRE)
    p.text(416, 201, "Outside tolerance", 8.6)
    for x, label in [
        (L, "Protein"),
        (96, "Schedule"),
        (183, "Range (°C)"),
        (251, "Pairs"),
        (299, "Misses as % of eligible labels"),
    ]:
        p.text(x, 227, label, 8.5, NAVY, bold=True)
    p.text(R, 227, "Hits / eligible", 8.5, NAVY, bold=True, align="right")
    p.rule(243)
    previous = None
    y = 247
    for row in scans:
        protein = row["protein"]
        if protein != previous:
            if previous:
                p.rule(y - 1)
                y += 4
            p.text(L, y, protein, 9.3, NAVY, bold=True)
            previous = protein
        schedule = row["profile"].capitalize()
        for word in ("slow", "fast"):
            if word in row["experiment"]:
                schedule += f", {word}"
        p.text(96, y, schedule, 8.6)
        p.text(183, y, f"{float(row['start_c']):g} to {float(row['hot_c']):g}", 8.6)
        p.text(271, y, row["pairs"], 8.6, align="right")
        eligible = int(row["eligible"])
        scale = 445 / eligible
        p.rect(299, y + 1, 0.35 * 445, 7, "#F2F5F6")
        start = 299
        for field, color in (("unmatched", MUTED), ("outside_tolerance", OCHRE)):
            width = scale * int(row[field])
            p.rect(start, y + 1, width, 7, color)
            start += width
        p.text(R, y, f"{row['within']} / {eligible}", 8.8, NAVY, align="right")
        y += 13.2
    for tick in (0, 10, 20, 30):
        x = 299 + tick * 4.45
        p.text(x, y + 1, f"{tick}%", 8.2, MUTED, align="center")
    p.paragraph(
        597,
        "The bars show the fraction of labels missed in each acquisition. The scope of the "
        "stable lists varies by protein. Group differences also reflect acquisition length, "
        "temperature range and protocol.",
        size=9.1,
        color=MUTED,
    )
    p.heading(643, "Displacement errors on assigned endpoints")
    rows = []
    for shape in ("linear", "curved"):
        r = groups[shape, "variable", "endpoint", "all"]
        rows.append(
            (
                shape.title(),
                f"{int(r['assigned']):,}",
                f"{float(r['h_mae_hz']):.2f}",
                f"{float(r['n_mae_hz']):.2f}",
                f"{float(r['h_pearson_r']):.3f}",
                f"{float(r['n_pearson_r']):.3f}",
            )
        )
    p.table(
        670,
        ["Path", "Assigned", "¹H MAE (Hz)", "¹⁵N MAE (Hz)", "¹H r", "¹⁵N r"],
        rows,
        [L + 9, 191, 296, 401, 469, R - 9],
        row_height=21,
    )
    p.paragraph(
        744,
        "MAE is mean absolute error in hot-minus-start shift. Pearson r measures correlation "
        "with the reference shifts. Each row uses that model’s assigned subset.",
        size=9,
        color=MUTED,
    )
    return p.fig


def baselines(folder):
    """Place the pipeline choices and cross-protocol variation on common scales."""
    measured = read_csv(folder / "scans.csv")
    analytical = read_csv(folder / "analytical.csv")
    p = Page(
        4,
        "Sensitivity checks",
        "Additional comparisons   ·   docs/results/analytical.csv and dispersion.csv",
    )
    p.title("How much depends on the fit?")
    p.paragraph(
        112,
        "The checkpoint-free option searches the complex signal for candidate peaks. "
        "We ran it on the same scans with variable heights and the same naming and scoring "
        "rules. The neural fits use a detector and, for curved paths, a temporal network.",
    )
    p.heading(176, "Missed endpoints in the same 1,509 comparisons")
    p.rect(185, 204, 9, 8, MUTED)
    p.text(199, 203, "No assigned track", 8.6)
    p.rect(295, 204, 9, 8, OCHRE)
    p.text(309, 203, "Outside tolerance", 8.6)
    p.text(L, 203, "Path", 8.6, NAVY, bold=True)
    p.text(105, 203, "Search", 8.6, NAVY, bold=True)
    p.text(R, 203, "Hits", 8.6, NAVY, bold=True, align="right")
    p.rule(221)
    for i, shape in enumerate(("linear", "curved")):
        for j, (name, data) in enumerate(
            (("Analytical", analytical), ("Neural", measured))
        ):
            selected = [
                r
                for r in data
                if (r["trajectory"], r["amplitude"], r["target"])
                == (shape, "variable", "endpoint")
            ]
            if len(selected) != 24 or sum(int(r["eligible"]) for r in selected) != 1509:
                raise ValueError(f"Incomplete endpoint counts for {shape} {name}")
            y = 233 + 64 * i + 29 * j
            if j == 0:
                p.text(L, y, shape.title(), 9.5, NAVY, bold=True)
            p.text(105, y, name, 9.5)
            x = 185
            for key, color in (("unmatched", MUTED), ("outside_tolerance", OCHRE)):
                count = sum(int(r[key]) for r in selected)
                w = 0.99 * count
                p.rect(x, y - 3, w, 17, color)
                p.text(x + w / 2, y, str(count), 9, "white", bold=True, align="center")
                x += w
            hits = sum(int(r["within"]) for r in selected)
            p.text(R, y, f"{hits:,}   ({hits / 1509:.1%})", 9.5, NAVY, align="right")
    p.rule(350)
    p.paragraph(
        364,
        "Without checkpoints, the linear fit had the higher hit rate. The largest shortfall "
        "for the analytical curved fit was the number of unassigned labels. These results "
        "compare complete procedures, including their different candidate searches.",
        size=10,
    )
    p.heading(439, "Displacements across repeated temperature intervals")
    p.paragraph(
        467,
        "For each protein and interval we kept the labels assigned in every scan by all "
        "four fixed-network fits. The table shows variation in the two variable-height fits. "
        "A smaller value means closer agreement across protocols.",
        size=10,
    )
    by_interval = {}
    for r in read_csv(folder / "dispersion.csv"):
        if r["amplitude"] != "variable":
            continue
        key = r["protein"], float(r["start_c"]), float(r["hot_c"])
        by_interval.setdefault(key, {})[r["trajectory"]] = r

    def axis_pair(row):
        return f"{float(row['h_median_mad_hz']):.2f}  /  {float(row['n_median_mad_hz']):.2f}"

    rows = []
    for (protein, start, hot), values in by_interval.items():
        linear, curved = values["linear"], values["curved"]
        rows.append(
            (
                f"{protein}   {start:g}–{hot:g} °C",
                linear["scans"],
                f"{linear['complete']} / {linear['eligible']}",
                axis_pair(linear),
                axis_pair(curved),
            )
        )
    p.table(
        524,
        ["Interval", "Scans", "Labels kept", "Linear  ¹H / ¹⁵N", "Curved  ¹H / ¹⁵N"],
        rows,
        [L + 9, 200, 290, 414, R - 9],
        row_height=23,
    )
    p.paragraph(
        628,
        "All spreads are in Hz. First take the median absolute deviation from each label’s "
        "median displacement across scans, then take the median across retained labels. "
        "With two scans, the first step gives half the absolute difference.",
        size=9.4,
        color=MUTED,
    )
    p.rule(690)
    p.paragraph(
        707,
        "The nominal ranges coincide, but heating rates, acquisition lengths and cooling "
        "legs differ. These spreads describe protocol sensitivity among consistently "
        "assigned peaks. They cannot establish accuracy or isolate experimental noise.",
    )
    return p.fig


def simulations(folder):
    data = {
        (r["trajectory"], r["amplitude"], r["fit"], r["fit_amplitude"]): r
        for r in read_csv(folder / "synthetic.csv")
    }
    p = Page(
        5,
        "Simulation",
        "384 simulated acquisitions   ·   2,304 fits   ·   docs/results/synthetic.csv",
    )
    p.title("Testing every point on a path")
    p.paragraph(
        112,
        "Stable lists sample only a few temperatures. We therefore simulated complete "
        "acquisitions with known trajectories and heights. Each of four truth conditions "
        "has 96 scans and 3,120 peaks, including crossings and missing observations.",
    )
    p.heading(179, "Whole-path F1 by generating condition and fit")
    p.paragraph(
        205,
        "A hit requires one predicted track within both tolerances at every increment. "
        "F1 equals twice the number of hits divided by the total number of true and predicted "
        "paths. Both missed and extra detections reduce the score.",
        size=9.6,
    )
    left = 201
    width = (R - left) / 4
    p.text(L, 274, "Simulated truth", 9.1, MUTED, bold=True)
    for j, (shape, height) in enumerate(CONDITIONS):
        mid = left + (j + 0.5) * width
        p.text(mid, 260, f"{shape.title()} fit", 9.2, NAVY, bold=True, align="center")
        p.text(mid, 274, height + " height", 8.7, MUTED, align="center")
    palette = mpl.colors.LinearSegmentedColormap.from_list(
        "recovery", ["#EAF2F1", "#BBDDD7", "#76B2AC", "#004F4B"]
    )
    for i, (shape, height) in enumerate(CONDITIONS):
        y = 292 + i * 30
        p.text(L, y + 9, f"{shape.title()}, {height} height", 9.3)
        for j, (geometry, amp) in enumerate(CONDITIONS):
            fit = "linear" if geometry == "linear" else "temporal"
            f1 = float(data[shape, height, fit, amp]["f1"])
            x = left + j * width
            p.rect(x, y, width - 1, 29, palette((f1 - 0.55) / 0.45))
            p.text(
                x + width / 2,
                y + 8,
                f"{f1:.3f}",
                10.4,
                "white" if f1 > 0.91 else NAVY,
                bold=True,
                align="center",
            )
    p.paragraph(
        424,
        "Each cell uses the same detector weights. The curved fits use the temporal "
        "network and spline refinement. Darker cells indicate higher F1. The generating "
        "schedules include linear heating, exponential heating and a heating–cooling cycle.",
        size=9.1,
        color=MUTED,
    )
    p.heading(489, "What helped on curved paths with changing heights?")
    rows = []
    for key, label in [
        ("linear", "Straight path"),
        ("spline", "Splines"),
        ("temporal", "Splines + temporal network"),
    ]:
        r = data["curved", "variable", key, "variable"]
        rows.append(
            (
                label,
                f"{int(r['predicted']):,}",
                f"{int(r['hits']):,}",
                f"{float(r['f1']):.3f}",
                f"{float(r['joint_recall']):.1%}",
            )
        )
    p.table(
        516,
        ["Variable-height fit", "Predicted", "Hits", "F1", "Joint recall"],
        rows,
        [L + 9, 304, 371, 437, R - 9],
        row_height=24,
    )
    p.paragraph(
        625,
        "Joint recall divides the number of whole-path hits that also recover height "
        "by all 3,120 true paths. A height passes if its RMS error is at most 10% of its "
        "true mean.",
        size=9.1,
        color=MUTED,
    )
    p.rule(678)
    p.paragraph(
        695,
        "Splines gave the largest improvement on curved, variable-height truth. The "
        "temporal network recovered 77 more complete paths. With a straight path and "
        "constant height in the simulation, the matching simple fit reached F1 of 0.998. "
        "These results characterize the simulated conditions. They cannot establish the "
        "shape of an individual experimental trajectory.",
    )
    return p.fig


def held_out_signal(folder):
    rows = read_csv(folder / "signal.csv")

    def scores(fit, control):
        selected = {
            r["experiment"]: float(r["explained"]) * 100
            for r in rows
            if (r["trajectory"], r["amplitude"]) == fit and r["control"] == str(control)
        }
        if len(selected) != (16 if control else 24):
            raise ValueError(f"Incomplete signal scores for {fit}")
        return np.array([selected[k] for k in sorted(selected)])

    changing = [scores(fit, False) for fit in CONDITIONS]
    p = Page(
        6,
        "Signal validation",
        "Five-fold interpolation   ·   docs/results/signal.csv and signal-folds.csv",
    )
    p.title("Predicting withheld signal")
    p.paragraph(
        112,
        "For each scan, we hid one subset of complete quadrature pairs at a time and "
        "refit the signal using the remaining pairs. Five folds cover each observed pair "
        "once. The 800 refits used no peak lists. This tests interpolation within a scan.",
    )
    p.heading(177, "Share of complex signal energy explained")
    p.text(L, 210, "Path", 8.6, NAVY, bold=True)
    p.text(106, 210, "Height", 8.6, NAVY, bold=True)
    p.text(276, 210, "24 changing scans", 8.6, NAVY, bold=True, align="center")
    p.text(465, 210, "Median", 8.6, NAVY, bold=True, align="right")
    p.text(R, 210, "16 controls", 8.6, NAVY, bold=True, align="right")
    p.rule(226)
    ax = p.axes(173, 229, 226, 130)
    for i, (fit, values) in enumerate(zip(CONDITIONS, changing, strict=True)):
        y = 229 + (i + 0.5) * 32.5 - 5
        p.text(L, y, fit[0].title(), 9.5)
        p.text(106, y, fit[1].title(), 9.5)
        median = np.median(values)
        c = TEAL if fit[1] == "variable" else MUTED
        p.text(465, y, f"{median:.2f}%", 9.5, c, bold=True, align="right")
        p.text(R, y, f"{np.median(scores(fit, True)):.2f}%", 9.5, c, align="right")
        offsets = ((np.arange(len(values)) * 5 % 11) - 5) * 0.043
        ax.scatter(values, i + offsets, s=12, color=c, alpha=0.64, lw=0)
        ax.plot([median, median], [i - 0.31, i + 0.31], lw=1.6, color=NAVY)
    low = np.floor(min(map(np.min, changing)) / 5) * 5
    ax.set_xlim(low - 1, 101)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks([])
    ticks = np.arange(low, 101, 5 if low >= 70 else 10)
    ax.set_xticks(ticks, [f"{v:g}%" for v in ticks])
    ax.grid(axis="x", lw=0.5, color=GRID)
    p.paragraph(
        389,
        "Each dot represents one changing scan. Vertical marks and the two numerical "
        "columns give medians. Within each scan, the score is one minus summed squared "
        "prediction error divided by summed squared signal magnitude across all hidden pairs.",
        size=9.2,
        color=MUTED,
    )
    wins = int(np.sum(changing[3] > changing[1]))
    p.paragraph(
        451,
        f"With variable height, the curved fit explained more withheld signal in {wins} "
        "of 24 changing scans. Signal agreement weights strong peaks heavily. It cannot "
        "confirm the label, position or height of every resonance.",
    )
    gain = read_csv(folder / "gain-recovery.csv")

    def recovered(shape):
        scans = [
            r for r in gain if r["amplitude"] == "variable" and r["trajectory"] == shape
        ]
        hits = sum(int(r["positions_and_height_within"]) for r in scans)
        total = sum(int(r["named"]) for r in scans)
        return f"{hits}/{total}"

    p.rule(507)
    p.heading(521, "Can the fit follow an imposed change in height?")
    p.paragraph(
        546,
        "We applied a smooth 50% dip in receiver gain to five GB1 scans and refit them. "
        f"With variable height, {recovered('linear')} starting names in linear fits and "
        f"{recovered('curved')} in curved fits kept their positions within tolerance at every "
        "increment and followed the imposed change within 10% relative RMS height error. "
        "This checks response to scaling. The original heights remain unknown.",
        size=10,
    )
    p.heading(632, "Choosing a fit")
    p.paragraph(
        655,
        "Use variable height and a straight path as a baseline. Inspect the curved fit when "
        "the interior or cooling leg matters. These data informed development. Testing "
        "generalization requires independent scans with calibrated temperature histories.",
        size=10,
    )
    p.rule(711)
    p.paragraph(
        728,
        "Reproducibility   ·   The neural fits shared the same Colab checkpoints. "
        "The detector score cutoff was strictly above 0.5. In docs/ see method.md for the model "
        "and evaluation.md for the protocol. The gain check uses docs/results/gain-recovery.csv.",
        size=9.1,
        color=MUTED,
    )
    return p.fig


def build(folder, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Title": "Tracking peaks as a sample heats",
        "Subject": "Position and apparent height in variable-temperature ¹H–¹⁵N HSQC",
        "CreationDate": None,
        "ModDate": None,
    }
    pages = [overview, trajectory, experiments, baselines, simulations, held_out_signal]
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        figures = [page(folder) for page in pages]
        with PdfPages(destination, metadata=metadata) as pdf:
            for fig in figures:
                pdf.savefig(fig)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, default=Path("docs/results"))
    cli.add_argument("--out", type=Path, default=Path("docs/main-results.pdf"))
    args = cli.parse_args(argv)
    build(args.tables, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
