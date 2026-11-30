"""Two figures for the Amendment 19 fine-tuning grid on the origin benchmark.

    .venv/bin/python scripts/plot_np_origin_finetune.py

Reads runs/finetune_a19/results_per_run.csv and runs/probe_np/results_per_run.csv
(both written by scripts/evaluate.py) and writes into docs/figures/:

    np_origin_finetune_arms      every arm minus the untrained encoder, per budget
    np_origin_corpus_vs_noise    COCONUT minus PubChem beside the noise floor

Every number is an AUROC difference in points, paired on the split. The three
origin tasks share their molecules and splits, so they are averaged inside a
split first and intervals are 95 percent t-intervals over the ten splits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402
    BLUE,
    GREY,
    HAIR,
    INK,
    MUTED,
    PAGE,
    VERMILLION,
    use,  # noqa: E402
)
from _figstyle import save as save_figure  # noqa: E402

ORANGE, NEUTRAL = VERMILLION, GREY
INK_SOFT, GRID, AXIS = MUTED, HAIR, "#9A9A9A"
KEYS = ["task", "seed", "label_count"]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
P25 = ["pubchem_n25000_s0", "pubchem_n25000_s1"]
P5 = ["pubchem_n5000_s0", "pubchem_n5000_s1"]
C25, C5 = ["coconut_noleakskel_n25000_s0"], ["coconut_noleakskel_n5000_s0"]


def load(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=5000).filter(pl.col("metric") == "auroc")


def arm(frame: pl.DataFrame, names: list[str], column: str) -> pl.DataFrame:
    return (
        frame.filter(pl.col("arm").is_in(names))
        .group_by(KEYS)
        .agg(pl.col("value").mean().alias(column))
    )


def contrast(frame: pl.DataFrame, a: list[str], b: list[str], budget: int) -> tuple[float, float]:
    """Mean and 95 percent half-width of a minus b, in points, over splits."""
    joined = arm(frame, a, "x").join(arm(frame, b, "y"), on=KEYS)
    block = joined.filter(pl.col("label_count") == budget).with_columns(
        ((pl.col("x") - pl.col("y")) * 100).alias("d")
    )
    values = block.group_by("seed").agg(pl.col("d").mean())["d"].to_numpy()
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5
    return float(values.mean()), float(half)


def style(ax: plt.Axes, axis: str) -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=AXIS, labelcolor=INK, labelsize=7.6, length=2.4, width=0.6)


CAPTIONS: dict = {}


def save(fig: plt.Figure, stem: str) -> None:
    print(save_figure(fig, stem, caption=CAPTIONS.get(stem)))


def arms_figure(fine: pl.DataFrame) -> None:
    rows = [
        ("Released CheMeleon (944k)", ["released"], BLUE, "s", False),
        ("COCONUT 25k", C25, ORANGE, "D", True),
        ("PubChem 25k", P25, BLUE, "o", True),
        ("COCONUT 5k", C5, ORANGE, "D", True),
        ("PubChem 5k", P5, BLUE, "o", True),
        ("Chemprop + descriptors", ["chemprop_descriptors"], NEUTRAL, "o", True),
        ("Chemprop, small network", ["chemprop"], NEUTRAL, "o", True),
        ("Morgan fingerprints + forest", ["forest"], NEUTRAL, "o", True),
    ]
    budgets = [100, 500, 1000, 5000]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 3.3), sharey=True)
    for mark, ax, budget in zip("abcd", axes, budgets, strict=True):
        style(ax, "x")
        ax.axvline(0, color=INK_SOFT, linewidth=0.9, zorder=1)
        for y, (_, names, colour, marker, filled) in enumerate(rows):
            mean, half = contrast(fine, names, ["scratch"], budget)
            ax.errorbar(
                [mean],
                [y],
                xerr=[half],
                fmt=marker,
                color=colour,
                markersize=4.5,
                markerfacecolor=colour if filled else "white",
                markeredgecolor="white" if filled else colour,
                markeredgewidth=0.7 if filled else 1.0,
                elinewidth=1.3,
                zorder=3,
            )
        ax.axhline(4.5, color=AXIS, linewidth=0.6, linestyle=(0, (3, 3)))
        ax.set_title(
            f"({mark}) {budget:,} labels", fontsize=8.6, color=INK, loc="left", fontweight="bold"
        )
        ax.set_xlim(-10, 10)
        ax.set_xticks([-5, 0, 5])
        ax.set_xlabel("AUROC points", fontsize=7.8, color=INK_SOFT, labelpad=3)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=7.8, color=INK)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    axes[-1].text(9.6, 4.58, "not pretrained", fontsize=7, color=INK_SOFT, va="bottom", ha="right")
    axes[-1].text(9.6, 4.42, "pretrained", fontsize=7, color=INK_SOFT, va="top", ha="right")
    fig.suptitle(
        "Pretraining helps on biological origin; COCONUT and PubChem cannot be told apart",
        fontsize=9.5,
        color=INK,
        x=0.008,
        ha="left",
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.008,
        0.925,
        "Each point is a model minus the same network with no pretraining, so right of zero is "
        "better. Benchmark: plant, fungal and\nbacterial origin of 60,170 natural products.",
        fontsize=8,
        color=INK_SOFT,
        ha="left",
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.008,
        0.015,
        "Mean and 95% interval over the ten scaffold splits, the three origin tasks averaged "
        "inside each split; 1,320 fine-tuning cells. COCONUT: one corpus\ndraw per size, "
        "benchmark molecules removed. PubChem: two draws per size, benchmark molecules retained.",
        fontsize=7.4,
        color=INK_SOFT,
        ha="left",
        va="bottom",
        linespacing=1.45,
    )
    fig.subplots_adjust(left=0.218, right=0.99, top=0.745, bottom=0.235, wspace=0.08)
    CAPTIONS["np_origin_finetune_arms"] = (
        "Pretraining improves on the untrained network on the biological-origin benchmark, and "
        "the natural-product corpus is not distinguishable from the general one. Each point is "
        "an arm minus the same architecture trained from scratch, in AUROC points, paired over "
        "the ten frozen Murcko-scaffold splits, with the three origin tasks (plant, fungal, "
        "bacterial) averaged inside a split before pairing; bars are 95% Student-t intervals "
        "over splits. Rows above the dashed line were not pretrained. At every budget the "
        "COCONUT and PubChem intervals overlap each other heavily, which means the design does "
        "not separate them rather than that they are equal. COCONUT draws have had the "
        "benchmark molecules removed; the PubChem draws shown here have not, an asymmetry that "
        "favours PubChem if it matters at all."
    )
    save(fig, "np_origin_finetune_arms")


def noise_figure(fine: pl.DataFrame, probe: pl.DataFrame) -> None:
    panels = [
        ("Fine-tuned, 25k corpus", fine, C25, P25, [100, 500, 1000, 5000]),
        ("Fine-tuned, 5k corpus", fine, C5, P5, [100, 500, 1000, 5000]),
        ("Linear probe, 25k corpus", probe, C25, P25, [100, 500, 1000]),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(PAGE, 3.2), sharey=True, gridspec_kw={"width_ratios": [4, 4, 3]}
    )
    for mark, ax, (title, frame, coconut, pubchem, budgets) in zip(
        "abc", axes, panels, strict=True
    ):
        style(ax, "y")
        ax.axhline(0, color=INK_SOFT, linewidth=0.9, zorder=1)
        for x, budget in enumerate(budgets):
            mean, half = contrast(frame, pubchem[:1], pubchem[1:], budget)
            ax.errorbar(
                [x - 0.14],
                [mean],
                yerr=[half],
                fmt="o",
                color=NEUTRAL,
                markersize=4.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
                elinewidth=1.3,
                zorder=3,
            )
            mean, half = contrast(frame, coconut, pubchem, budget)
            ax.errorbar(
                [x + 0.14],
                [mean],
                yerr=[half],
                fmt="D",
                color=ORANGE,
                markersize=4.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
                elinewidth=1.3,
                zorder=4,
            )
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f"{b:,}" for b in budgets])
        ax.set_xlim(-0.5, len(budgets) - 0.5)
        ax.set_ylim(-7.2, 4.2)
        ax.set_title(f"({mark}) {title}", fontsize=8.4, color=INK, loc="left", fontweight="bold")
        ax.set_xlabel("labelled training molecules", fontsize=7.8, color=INK_SOFT, labelpad=3)
    axes[0].set_ylabel("difference in AUROC points", fontsize=7.8, color=INK_SOFT, labelpad=3)
    handles = [
        Line2D(
            [],
            [],
            color=NEUTRAL,
            marker="o",
            markeredgecolor="white",
            markersize=4.5,
            linewidth=1.3,
            label="noise floor: one PubChem draw minus another",
        ),
        Line2D(
            [],
            [],
            color=ORANGE,
            marker="D",
            markeredgecolor="white",
            markersize=4.5,
            linewidth=1.3,
            label="COCONUT minus PubChem",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=7.8,
        labelcolor=INK,
        handlelength=2.0,
        columnspacing=2.0,
        bbox_to_anchor=(0.56, 0.115),
    )
    fig.suptitle(
        "COCONUT against PubChem is no bigger than redrawing PubChem",
        fontsize=9.5,
        color=INK,
        x=0.008,
        ha="left",
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.008,
        0.925,
        "Biological-origin benchmark. If pretraining on natural products helped, the orange "
        "points would sit clearly above zero\nand above the grey ones. They do not.",
        fontsize=8,
        color=INK_SOFT,
        ha="left",
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.008,
        0.012,
        "Mean and 95% interval over the ten scaffold splits, the three origin tasks averaged "
        "inside each split.\nCOCONUT is one draw against the mean of two PubChem draws. The "
        "linear probe in (c) is exploratory and was not pre-registered.",
        fontsize=7.4,
        color=INK_SOFT,
        ha="left",
        va="bottom",
        linespacing=1.45,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.745, bottom=0.315, wspace=0.07)
    CAPTIONS["np_origin_corpus_vs_noise"] = (
        "The difference between pretraining on natural products and on general chemistry is no "
        "larger than the difference between two draws of general chemistry. Grey: one PubChem "
        "draw minus another, which differ only in the molecules each draw took. Orange: COCONUT "
        "minus the mean of those two PubChem draws. Both are AUROC differences in points, "
        "paired over the ten frozen Murcko-scaffold splits with the three origin tasks averaged "
        "inside a split, and bars are 95% Student-t intervals over splits. At every budget in "
        "every panel the orange interval overlaps the grey one, so the corpus difference is "
        "inside the noise the design cannot resolve. (a) and (b) fine-tune the whole network at "
        "two corpus sizes; (c) freezes the encoder and fits a linear probe, which was "
        "exploratory and not pre-registered."
    )
    save(fig, "np_origin_corpus_vs_noise")


def main() -> None:
    use()
    fine = load(ROOT / "runs" / "finetune_a19" / "results_per_run.csv")
    probe = load(ROOT / "runs" / "probe_np" / "results_per_run.csv")
    arms_figure(fine)
    noise_figure(fine, probe)


if __name__ == "__main__":
    main()
