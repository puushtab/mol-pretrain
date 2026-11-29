"""Did a volatile-oriented pretraining corpus help on vapour pressure?

    .venv/bin/python scripts/plot_volatile_corpora.py

One panel per label budget. Each mark is one pretrained model minus a general
PubChem model of the same size, paired on the ten frozen splits, with the sign
flipped so that right of zero means the volatile corpus is better. The grey
band is how far apart two general PubChem models of the same size land on the
same splits: a mark inside it is indistinguishable from redrawing PubChem.

Writes docs/figures/volatile_corpora.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib import font_manager
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "volatile_corpora.png"
for f in Path("/usr/share/fonts/abattis-cantarell").glob("*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Cantarell"

ORANGE, BLUE, INK, SOFT, GRID = "#eb6834", "#2a78d6", "#16181c", "#5c6169", "#e3e5e8"
PUBCHEM_10K = ["pubchem_n10000_s0", "pubchem_n10000_s1"]
PUBCHEM_25K = ["pubchem_n25000_s0", "pubchem_n25000_s1"] + [
    f"pubchem_noleak_n25000_s{i}" for i in range(3)
]
PUBCHEM_50K = ["pubchem_n50000_s0", "pubchem_n50000_s1"]
# (label, the arm, the general-PubChem models of the same size, colour, marker)
ARMS = [
    ("Pyrfume odorants\n8,319 molecules", "pyrfume_noleakskel_n8319_s0", PUBCHEM_10K, ORANGE, "D"),
    (
        "PubChem, volatile-like\n10,000 molecules",
        "pubchem_volatilelike_noleakskel_n10000_s0",
        PUBCHEM_10K,
        BLUE,
        "o",
    ),
    (
        "PubChem, volatile-like\n25,000 molecules",
        "pubchem_volatilelike_noleakskel_n25000_s0",
        PUBCHEM_25K,
        BLUE,
        "s",
    ),
    (
        "PubChem, volatile-like\n50,000 molecules",
        "pubchem_volatilelike_noleakskel_n50000_s0",
        PUBCHEM_50K,
        BLUE,
        "^",
    ),
]
BUDGETS = [
    (100.0, "100 labels"),
    (500.0, "500 labels"),
    (1000.0, "1,000 labels"),
    (-1.0, "all labels"),
]


def load() -> pl.DataFrame:
    frame = pl.read_csv(
        ROOT / "runs" / "finetune_bench" / "results_per_run.csv", infer_schema_length=100000
    )
    return frame.with_columns(pl.col("label_count").fill_null(-1.0).alias("budget"))


def per_split(frame: pl.DataFrame, arms: list[str], budget: float) -> pl.DataFrame:
    """One row per split: the arm's models averaged inside the split."""
    return (
        frame.filter(
            pl.col("arm").is_in(arms)
            & (pl.col("task") == "vapor_pressure")
            & (pl.col("budget") == budget)
        )
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def contrast(frame, arms_a, arms_b, budget) -> tuple[float, float]:
    """a minus b, negated because RMSE is lower-is-better, over the paired splits."""
    joined = per_split(frame, arms_a, budget).join(
        per_split(frame, arms_b, budget), on="seed", suffix="_b"
    )
    values = ((joined["v"] - joined["v_b"]) * -1.0).to_numpy()
    n = len(values)
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


frame = load()
fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.95))
fig.subplots_adjust(left=0.265, right=0.99, top=0.78, bottom=0.165, wspace=0.16)
for ax, (budget, title) in zip(axes, BUDGETS, strict=True):
    # The noise floor: two general PubChem models of one size against each other.
    floor_mean, floor_half = contrast(frame, [PUBCHEM_25K[0]], [PUBCHEM_25K[1]], budget)
    ax.axvspan(-abs(floor_half), abs(floor_half), color=GRID, lw=0, zorder=1)
    for y, (_label, arm, reference, colour, marker) in enumerate(ARMS):
        mean, half = contrast(frame, [arm], reference, budget)
        ax.errorbar(
            mean,
            y,
            xerr=half,
            fmt=marker,
            color=colour,
            ms=6,
            lw=1.6,
            mec="white",
            mew=0.8,
            zorder=3,
        )
    ax.axvline(0, color=INK, lw=1, zorder=2)
    ax.set_ylim(len(ARMS) - 0.4, -0.6)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([a[0] for a in ARMS] if ax is axes[0] else [], fontsize=7.6, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7, colors=SOFT, length=2.5, width=0.6, pad=2)
    ax.locator_params(axis="x", nbins=3)
    ax.margins(x=0.12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdb8")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", color=INK, pad=6)
axes[0].set_xlabel("worse  ←                → better", fontsize=7, color=SOFT, loc="left")
fig.text(
    0.012,
    0.955,
    "Vapour pressure: each volatile-oriented model minus a general PubChem model of the same size",
    fontsize=8.8,
    fontweight="bold",
    color=INK,
    va="top",
)
fig.text(
    0.012,
    0.895,
    "Paired over the ten splits. Grey band: how far apart two general PubChem "
    "models land on the same splits.",
    fontsize=7.2,
    color=SOFT,
    va="top",
)
fig.savefig(OUT, dpi=400, facecolor="white")
print(OUT)
