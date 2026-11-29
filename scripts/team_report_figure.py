"""Figure 1 of the team report: one dot per pretrained model, on each benchmark.

    .venv/bin/python scripts/team_report_figure.py

Writes docs/figures/team_report_models.png, which scripts/team_report.py places in the PDF.

Each dot is ONE pretrained checkpoint, its score averaged over the ten frozen
splits (and over the three tasks on biological origin), at the largest label
budget. The checkpoint is the honest unit for a claim about a corpus, so the
spread of the dots inside a row is the spread between models of one corpus.

Drawn at the size it is printed (166 mm wide), so the type is the size the
reader sees. RMSE axes are reversed so that right is better in every panel.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "figures" / "team_report_models.png"
)
for f in Path("/usr/share/fonts/abattis-cantarell").glob("*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Cantarell"

BLUE, ORANGE, GREEN, INK, SOFT, GRID = (
    "#2a78d6",
    "#eb6834",
    "#1b7f5e",
    "#16181c",
    "#5c6169",
    "#e3e5e8",
)


def load(name):
    d = pl.read_csv(ROOT / "runs" / name / "results_per_run.csv", infer_schema_length=100000)
    return d.with_columns(pl.col("label_count").cast(pl.Float64))


A19, BENCH = load("finetune_a19"), load("finetune_bench")
ORIGIN = ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"]
PANELS = [
    ("Biological origin", "AUROC · 5,000 labels", A19, ORIGIN, 5000.0, True),
    ("PTP1B inhibition", "error (RMSE) · all 365 labels", BENCH, ["ptp1b"], None, False),
    ("Vapour pressure", "error (RMSE) · all 1,894 labels", BENCH, ["vapor_pressure"], None, False),
]
PUBCHEM = [f"pubchem_n25000_s{i}" for i in range(2)] + [
    f"pubchem_noleak_n25000_s{i}" for i in range(3)
]
ROWS = [
    ("PubChem", "general chemistry · 5 models", PUBCHEM, BLUE, "o"),
    (
        "COCONUT",
        "natural products · 3 models",
        [f"coconut_noleakskel_n25000_s{i}" for i in range(3)],
        ORANGE,
        "D",
    ),
    (
        "ZINC",
        "natural-product-like · 3 models",
        [f"zinc_nplike_noleak_n25000_s{i}" for i in range(3)],
        GREEN,
        "^",
    ),
    (
        "ZINC",
        "general · 3 models",
        [f"zinc_general_noleak_n25000_s{i}" for i in range(3)],
        GREEN,
        "v",
    ),
]


def score(frame, tasks, budget, arm):
    rows = frame.filter(pl.col("task").is_in(tasks) & (pl.col("arm") == arm))
    rows = rows.filter(
        pl.col("label_count").is_null() if budget is None else pl.col("label_count") == budget
    )
    if rows.height == 0:
        raise SystemExit(f"no cells for {arm} on {tasks} at {budget}")
    return float(rows["value"].mean())


fig, axes = plt.subplots(1, 3, figsize=(6.54, 2.9))
fig.subplots_adjust(left=0.25, right=0.992, top=0.84, bottom=0.125, wspace=0.07)
# label bands: one above the first row, two below the last (the second is used on origin only)
TOP, BOTTOM = -1.0, len(ROWS) + 0.5
numbers = {}
for ax, (title, sub, frame, tasks, budget, higher) in zip(axes, PANELS, strict=True):
    numbers[title] = {}
    everything = []
    for y, (name, small, arms, colour, marker) in enumerate(ROWS):
        vals = sorted(score(frame, tasks, budget, a) for a in arms)
        numbers[title][f"{name}, {small}"] = [round(v, 3) for v in vals]
        everything += vals
        # every model gets its own height inside the row, so equal scores never hide each other
        n = len(vals)
        offsets = [(-0.24 + 0.48 * i / (n - 1)) for i in range(n)]
        ax.scatter(
            vals,
            [y + o for o in offsets],
            s=24,
            marker=marker,
            color=colour,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        if ax is axes[0]:
            ax.text(
                -0.045,
                y - 0.16,
                name,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color=INK,
            )
            ax.text(
                -0.045,
                y + 0.21,
                small,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.8,
                color=SOFT,
            )
    desc = score(frame, tasks, budget, "chemprop_descriptors")
    scratch = score(frame, tasks, budget, "scratch")
    numbers[title]["Chemprop + descriptors"] = round(desc, 3)
    numbers[title]["No pretraining"] = round(scratch, 3)
    ax.plot(
        [desc, desc], [TOP + 0.48, len(ROWS) - 0.5], color=INK, lw=1.15, ls=(0, (5, 3)), zorder=2
    )
    ax.plot(
        [scratch, scratch], [-0.5, len(ROWS) - 0.5], color=SOFT, lw=1.0, ls=(0, (1, 2)), zorder=2
    )
    refs = [desc, scratch]
    forest = None
    if frame.filter(pl.col("task").is_in(tasks) & (pl.col("arm") == "forest")).height:
        # the fingerprint model exists on origin only; it is the stronger simple baseline there
        forest = score(frame, tasks, budget, "forest")
        numbers[title]["Fingerprints + forest"] = round(forest, 3)
        ax.plot(
            [forest, forest],
            [-0.5, len(ROWS) + 0.02],
            color=INK,
            lw=0.9,
            ls=(0, (6, 2, 1, 2)),
            zorder=2,
        )
        refs.append(forest)
    lo, hi = min([*everything, *refs]), max([*everything, *refs])
    pad = (hi - lo) * 0.2
    ax.set_xlim(lo - pad, hi + pad)
    if not higher:
        ax.invert_xaxis()
    ax.set_ylim(BOTTOM + 0.1, TOP - 0.1)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=7.8, colors=SOFT, length=2.5, width=0.6, pad=2)
    ax.locator_params(axis="x", nbins=4)
    for side_name in ("top", "right", "left"):
        ax.spines[side_name].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdb8")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=16)
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=7.8, color=SOFT, va="bottom")

    def anchor(x, ax=ax):
        """Anchor a label so that it never runs past the edge of its panel."""
        fx = ax.transAxes.inverted().transform(ax.transData.transform((x, 0)))[0]
        return "right" if fx > 0.66 else ("left" if fx < 0.34 else "center")

    ax.text(
        desc,
        TOP + 0.22,
        "Chemprop + descriptors",
        fontsize=7.8,
        color=INK,
        ha=anchor(desc),
        va="center",
        fontweight="bold",
    )
    ax.text(
        scratch,
        len(ROWS) - 0.24,
        "no pretraining",
        fontsize=7.8,
        color=SOFT,
        ha="center" if forest is not None else anchor(scratch),
        va="center",
    )
    if forest is not None:
        ax.text(
            forest,
            len(ROWS) + 0.27,
            "fingerprint model",
            fontsize=7.8,
            color=INK,
            ha="right",
            va="center",
        )
    ax.set_xlabel("better  →", fontsize=7.8, color=SOFT, loc="right", labelpad=1)

fig.savefig(OUT, dpi=400, facecolor="white")
print(json.dumps(numbers))
