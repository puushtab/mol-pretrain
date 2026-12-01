"""One house style for every figure in the paper.

Import it and call `use()` before building a figure, then `save(fig, "name")`
instead of `fig.savefig`. Nothing here touches data: it sets type, colour, line
weights and output format, so that the figures look like one set and survive
being dropped into a manuscript.

    from _figstyle import BLUE, GREY, VERMILLION, save, use
    use()
    ...
    save(fig, "corpus_effect")          # writes the PDF and the PNG

WHY THESE CHOICES.

Type is Cantarell, a humanist sans with a real bold, at 9 pt. These figures
have to work twice: printed at a caption's size in a manuscript, and thrown on
a wall. A sans survives projection and a low-contrast room, where a Times-like
serif goes thin and muddy, and 9 pt in a seven-inch figure becomes about 15 pt
once that figure fills a slide. Panels are lettered, because a caption refers
to (a) and (b) and not to "the left one".

Cantarell has no mathematical italic, so mathtext is avoided entirely: units
are written out ("log10 mmHg") rather than set as formulae, which keeps one
typeface across every label in every figure.

Output is a vector PDF first and a 600 dpi PNG beside it. A reviewer zooming
into the PDF sees type, not pixels, and `pdf.fonttype = 42` embeds the fonts as
TrueType so the text can still be selected and searched.

Colour carries the corpus and nothing else, in a fixed order that never cycles:
a corpus keeps its colour in every figure, and the references (no pretraining,
Chemprop with descriptors) are grey, because they are not corpora. The five
colours are four of Okabe and Ito's colour-blind-safe set with a green moved
towards yellow. They were checked, not eyeballed: in OKLab (distance x100)
every pair is at least 15 apart in normal vision and at least 8 apart simulated
for deuteranopia, protanopia and tritanopia, the worst pair being 9.0. Okabe
and Ito's own green failed that last test against blue (5.4 under tritanopia),
which is why this green is not theirs. Marker shape repeats the distinction
anyway, so colour is never the only thing separating two series.

The grid is one axis only, drawn under the data, and the top and right spines
are dropped: a forest plot is read against its zero line, and a box around it
adds nothing to read.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"
FONT_DIR = Path("/usr/share/fonts/abattis-cantarell")

# A corpus keeps its colour across every figure. Never reassign these.
BLUE = "#0072B2"  # PubChem, and general libraries
VERMILLION = "#D55E00"  # COCONUT, and natural-product sources
GREEN = "#4C9F38"  # ZINC, both filtered and general
PURPLE = "#CC79A7"  # the volatile-selected arms
GREY = "#4D4D4D"  # the references: no pretraining, Chemprop + descriptors

INK = "#1A1A1A"  # body text and the zero line
MUTED = "#666666"  # subtitles, units, tick labels
HAIR = "#D9D9D9"  # grid
BAND = "#E6E6E6"  # the noise-floor band

# Widths in inches, for a manuscript that is 7 inches across inside its margins.
COLUMN = 3.4
PAGE = 7.0
WIDE = 9.0


def use() -> None:
    """Set the house style. Call once, before making a figure."""
    for font in FONT_DIR.glob("*.otf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Cantarell", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "axes.titleweight": "normal",
            "axes.labelcolor": INK,
            "axes.edgecolor": "#9A9A9A",
            "axes.linewidth": 0.6,
            "axes.grid": False,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "xtick.color": "#9A9A9A",
            "ytick.color": "#9A9A9A",
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.1,
            "lines.markersize": 4.5,
            "legend.frameon": False,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.4,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 600,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def grid(ax, axis: str = "x") -> None:
    """The one recessive grid line set a forest plot needs."""
    ax.grid(True, axis=axis, color=HAIR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def zoom_out(
    ax, factor: float = 2.0, lower: float | None = None, upper: float | None = None
) -> None:
    """Widen the x range `factor` times around its centre, staying inside [lower, upper].

    Autoscaling hugs the data, so a gap of 0.02 AUROC can fill a whole panel and
    look larger than it is. A wider window draws the same gaps at a calmer
    scale. If the widened window would cross a value the metric cannot reach
    (AUROC above 1, RMSE below 0), it slides back inside instead of shrinking,
    so the scale stays the one asked for. Call it after the data are drawn.
    """
    low, high = ax.get_xlim()
    centre, half = (low + high) / 2, factor * (high - low) / 2
    low, high = centre - half, centre + half
    if upper is not None and high > upper:
        low, high = low - (high - upper), upper
    if lower is not None and low < lower:
        low, high = lower, high + (lower - low)
    ax.set_xlim(low, high)


def letter(ax, mark: str, dx: float = -0.08, dy: float = 1.04) -> None:
    """Panel letter, for a caption that says "(a)"."""
    ax.text(
        dx,
        dy,
        f"({mark})",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )


def title(fig, text: str, sub: str | None = None, x: float = 0.008, y: float = 0.985) -> None:
    """A figure title in body-text size: a caption's first line, not a headline."""
    fig.text(x, y, text, fontsize=9.5, fontweight="bold", color=INK, va="top", ha="left")
    if sub:
        fig.text(
            x, y - 0.052, sub, fontsize=8.2, color=MUTED, va="top", ha="left", linespacing=1.35
        )


def note(fig, text: str, x: float = 0.008, y: float = 0.012) -> None:
    """The small print under a figure: what the intervals are, what was excluded."""
    fig.text(x, y, text, fontsize=7.4, color=MUTED, va="bottom", ha="left", linespacing=1.45)


def save(fig, stem: str, caption: str | None = None, pdf: bool = True) -> Path:
    """Write docs/figures/<stem>.{pdf,png}, and the caption beside them.

    The caption is the paragraph a manuscript puts under the figure: what the
    marks are, what the intervals mean, what was left out. It lives in its own
    file rather than inside the image, so that it can be pasted into the paper
    and so that the figure is not carrying four lines of small print. Keeping
    it here, written by the same script that drew the figure, is what stops the
    two from drifting apart.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"{stem}.png"
    if pdf:
        fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(png, dpi=600)
    plt.close(fig)
    if caption:
        (FIGURES / f"{stem}.caption.txt").write_text(" ".join(caption.split()) + "\n")
    return png
