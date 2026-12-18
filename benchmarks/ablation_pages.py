"""Show the paired component comparisons separately from the geometry study."""

from nmr_tracks.artifacts import read_csv

from .layout import MUTED, NAVY, OCHRE, TEAL, L, Page, R


def outcomes(folder):
    """Recover absolute scores, checking shared baselines across contrasts."""
    values = {}

    def add(model, key, value):
        if values.setdefault((model, key), value) != value:
            raise ValueError(f"Different {key} results for shared model {model}")

    for r in read_csv(folder / "measured.csv"):
        if r["assignments"] == "per_fit":
            for side in ("before", "after"):
                add(r[side], r["target"], int(r["hits_" + side]))
    for r in read_csv(folder / "signal.csv"):
        if r["control"] == "False":
            for side in ("before", "after"):
                add(r[side], "q", float(r["median_" + side]))
            if r["study"] in ("optimization", "points"):
                add(r["after"], "gain_pp", float(r["median_difference_pp"]))
                add(r["after"], "won", int(r["won"]))
    for r in read_csv(folder / "synthetic.csv"):
        if r["true_amplitude"] == "variable":
            for side in ("before", "after"):
                for key in ("f1", "joint_recall"):
                    add(
                        r[side],
                        r["true_trajectory"] + "_" + key,
                        float(r[key + "_" + side]),
                    )
    return values


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def paired_hits(p, folder):
    """Draw losses and gains on the same scale for each intervention."""
    rows = {
        (r["after"], r["assignments"]): r
        for r in read_csv(folder / "measured.csv")
        if r["study"] == "optimization" and r["target"] == "endpoint"
    }
    zero = 302
    scale = 2.45
    p.text(L, 204, "Intervention", 9, MUTED, bold=True)
    p.text(224, 204, "Hits / 1,509", 9, MUTED, bold=True, align="right")
    p.text(zero - 7, 204, "Lost", 9, OCHRE, bold=True, align="right")
    p.text(zero + 7, 204, "Gained", 9, TEAL, bold=True)
    p.text(485, 204, "Net", 9, MUTED, bold=True, align="right")
    p.text(R, 204, "Δ (pp)", 9, MUTED, bold=True, align="right")
    for block, shape in enumerate(("linear", "curved")):
        y = 224 + 77 * block
        p.rule(y - 4)
        p.text(L, y + 6, shape.title(), 9.5, NAVY, bold=True)
        for label, model, names in [
            ("Fixed, frozen", shape + "-fixed", "frozen"),
            ("Fixed, paired", shape + "-fixed", "per_fit"),
            ("Full, paired", shape, "per_fit"),
        ]:
            row = rows[model, names]
            gained, lost = int(row["gained"]), int(row["lost"])
            p.text(98, y + 6, label, 9.4)
            p.text(224, y + 6, f"{int(row['hits_after']):,}", 9.5, align="right")
            p.rect(zero - scale * lost, y + 7, scale * lost, 8, OCHRE)
            p.rect(zero, y + 7, scale * gained, 8, TEAL)
            p.text(zero - scale * lost - 4, y + 6, str(lost), 9, OCHRE, align="right")
            p.text(zero + scale * gained + 4, y + 6, str(gained), 9, TEAL)
            p.text(
                485,
                y + 6,
                f"{gained - lost:+d}".replace("-", "−"),
                9.7,
                NAVY,
                align="right",
                bold=True,
            )
            p.text(R, y + 6, signed(float(row["difference_pp"])), 9.5, align="right")
            y += 23
    p.rule(374)
    return rows


def optimization(folder):
    folder = folder / "ablations"
    data = outcomes(folder)
    p = Page(
        7,
        "Ablations   /   Signal fit",
        "Paired interventions   ·   docs/ablations.md and docs/results/ablations/",
    )
    p.title("What does optimization add?")
    p.paragraph(
        112,
        f"Direct neural predictions recovered {data['linear-direct', 'endpoint']:,} linear and "
        f"{data['curved-direct', 'endpoint']:,} curved endpoints. We optimized those same "
        "candidates against the complex signal. The full procedure also searches the residual "
        "and removes weak peaks. All changes below are relative to the direct predictions.",
    )
    p.heading(176, "Changes on the same 24 heating acquisitions")
    changes = paired_hits(p, folder)
    p.paragraph(
        386,
        "Fixed retains the original candidates. Frozen also retains their names. Paired assigns "
        "names again from the starting list after fitting. Later lists only score the results. "
        "Net is gains minus losses. Δ measures the change in percentage points (pp).",
        size=9.4,
        color=MUTED,
    )

    def contribution(shape):
        row = changes[shape, "per_fit"]
        from_missing = int(row["gained_from_unmatched"]) - int(row["lost_to_unmatched"])
        net = int(row["gained"]) - int(row["lost"])
        return f"{from_missing} of the {net}"

    p.paragraph(
        436,
        "With frozen names, the solver changed few endpoint outcomes. In the full procedures, "
        "transitions between an unassigned label and a hit accounted for a net "
        f"{contribution('linear')} additional linear hits and "
        f"{contribution('curved')} additional curved hits.",
        size=10,
    )
    p.heading(498, "Signal recovery improved even with fixed candidates")
    rows = []
    for shape in ("linear", "curved"):
        for suffix, label in [("-direct", "Direct"), ("-fixed", "Fixed"), ("", "Full")]:
            model = shape + suffix
            rows.append(
                [
                    shape.title(),
                    label,
                    f"{data[model, 'intermediate']:,}",
                    f"{data[model, 'q']:.2%}",
                    f"{data[model, shape + '_f1']:.3f}",
                    f"{data[model, shape + '_joint_recall']:.1%}",
                ]
            )
    p.table(
        524,
        ["Path", "Fit", "Middle / 1,913", "Signal Q", "Path F1", "Joint recall"],
        rows,
        [L + 8, 118, 275, 362, 445, R - 9],
        left=2,
        row_height=20,
    )
    p.paragraph(
        676,
        "Middle counts hits at intermediate temperatures after pairing. Q is the median on "
        "24 scans with omitted observations (page 6). F1 and joint recall use 3,120 simulated "
        "paths of the indicated shape with varying heights (page 5).",
        size=9.4,
        color=MUTED,
    )
    p.paragraph(
        726,
        "With fixed candidates, Q improved on all 24 heating scans. Median paired gains were "
        f"{data['linear-fixed', 'gain_pp']:.2f} pp for straight paths and "
        f"{data['curved-fixed', 'gain_pp']:.2f} pp for curved paths. On simulated curved paths, "
        "joint recall improved while whole-path F1 fell.",
        size=10,
    )
    return p.fig


def component_rows(data, models, *, joint=False):
    for model, label in models:
        row = [
            label,
            f"{data[model, 'endpoint']:,}",
            f"{data[model, 'intermediate']:,}",
            f"{data[model, 'q']:.3%}",
        ]
        if not joint:
            row.append(f"{data[model, 'linear_f1']:.3f}")
        row.append(f"{data[model, 'curved_f1']:.3f}")
        if joint:
            row.append(f"{data[model, 'curved_joint_recall']:.1%}")
        yield row


def components(folder):
    data = outcomes(folder / "ablations")
    p = Page(
        8,
        "Ablations   /   Model choices",
        "Component comparisons   ·   docs/ablations.md and docs/results/ablations/",
    )
    p.title("Detector and spline resolution")
    p.paragraph(
        112,
        "We changed the detection procedure first. Both detectors feed a signal fit and each "
        "has its own search policy and thresholds. For curved paths we then added the temporal "
        "network, which supplies position and height estimates and a nitrogen prior.",
    )
    columns = [L + 8, 248, 308, 379, 460, R - 9]
    headers = ["End", "Middle", "Signal Q"]
    p.heading(177, "The learned detector recovered more named endpoints")
    p.table(
        204,
        ["Path and search", *headers, "F1 linear", "F1 curved"],
        component_rows(
            data,
            [
                ("linear-analytical", "Linear, analytical"),
                ("linear", "Linear, learned"),
                ("curved-analytical", "Curved, analytical"),
                ("curved-spline", "Curved, learned"),
                ("curved", "Curved, learned + temporal"),
            ],
        ),
        columns,
        row_height=23,
    )
    p.paragraph(
        353,
        "End and middle count hits among 1,509 endpoints and 1,913 intermediate comparisons. "
        "Q is the median on 24 changing scans. F1 uses 3,120 simulated paths of each shape "
        "with variable height. Joint recall below also tests height accuracy on curved paths.",
        color=MUTED,
        size=9.4,
    )
    detector = data["curved-spline", "endpoint"] - data["curved-analytical", "endpoint"]
    temporal = data["curved", "endpoint"] - data["curved-spline", "endpoint"]
    p.paragraph(
        406,
        f"With splines, switching detectors gained {detector} endpoints while F1 fell on simulated "
        f"curved paths. The temporal network added {temporal} hits and raised curved-path F1 to "
        f"{data['curved', 'curved_f1']:.3f}.",
        size=10,
    )
    p.heading(467, "Control points per position coordinate")
    p.paragraph(
        492,
        "The adaptive fit uses 10 coefficients per axis for 64 increments and 17 for 128. "
        "All three fits use both networks, the entire acquisition grid and the same separate "
        "height basis. Penalties per coefficient stay fixed as knot spacing changes.",
        size=10,
    )
    p.table(
        547,
        ["Number per axis", *headers, "F1 curved", "Joint recall"],
        component_rows(
            data,
            [
                ("curved-k6", "6"),
                ("curved", "Adaptive (10 or 17)"),
                ("curved-k24", "24"),
            ],
            joint=True,
        ),
        columns,
        row_height=22,
    )
    p.paragraph(
        649,
        "Six coefficients gave the most endpoint hits. The adaptive fit led on intermediate "
        "positions and simulated curved paths. Using 24 coefficients improved Q over adaptive on "
        f"{data['curved-k24', 'won']} of 24 scans, with a median gain of "
        f"{data['curved-k24', 'gain_pp']:.3f} pp.",
        size=10,
    )
    p.rule(708)
    p.paragraph(
        723,
        "Planned comparisons   ·   Removing detector features and changing either network’s "
        "width require matched retraining. The repository includes Colab job definitions "
        "for those comparisons. All neural results shown here use the existing checkpoints.",
        color=MUTED,
        size=9.4,
    )
    return p.fig
