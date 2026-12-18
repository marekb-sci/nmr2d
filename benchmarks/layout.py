"""Shared physical layout, text and plot helpers for the results PDF."""

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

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
        self.text(R, 800, f"{number}   /   8", 9, NAVY, align="right", bold=True)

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
        contents = [headers, *rows]
        for i, row in enumerate(contents):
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
        self.rule(y + len(contents) * row_height)
