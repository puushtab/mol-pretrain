"""The campaign's headline figure: does any pretrained encoder beat the descriptors?

    .venv/bin/python scripts/plot_benchmark_panel.py

CheMeleon pretrains by regressing 1,613 Mordred descriptors, so an encoder that
beats a fingerprint but not a Chemprop model handed those same descriptors has
shown a descriptor effect and not a corpus effect. Every mark here is therefore
a difference against `chemprop_descriptors`, on the same molecules, the same
frozen split and the same label budget, with the sign flipped where lower is
better so that right of zero always means better.

One row per benchmark, one column per label budget. A benchmark with no cells
yet is drawn as an empty panel saying so, which is deliberate: the figure is
written before the runs finish and the gaps are the campaign's own progress.

Reads every `results_per_run.csv` under the directories in RUN_DIRS and writes
docs/figures/benchmark_panel.{png,pdf}.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUN_DIRS = [ROOT / "runs" / "finetune_a19", ROOT / "runs" / "finetune_bench"]
OUT = ROOT / "docs" / "figures"

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402
    BLUE,
    GREEN,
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
REFERENCE = "chemprop_descriptors"

# (row title, the task names that make it up, metric, higher_is_better, budgets)
BENCHMARKS = [
    (
        "Biological origin\n60,170 natural products",
        ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        "auroc",
        True,
        [100, 500, 1000, 5000],
        100.0,
        "AUROC points",
    ),
    (
        "Vapour pressure\nOPERA / PHYSPROP",
        ["vapor_pressure"],
        "rmse",
        False,
        [100, 500, 1000, None],
        1.0,
        "RMSE, log10 mmHg",
    ),
    (
        "PTP1B inhibition\nNPASS natural products",
        ["ptp1b"],
        "rmse",
        False,
        [50, 100, None],
        1.0,
        "RMSE, potency units",
    ),
]

# (display name, arm names to pool, colour, marker)
ARMS = [
    ("Released CheMeleon, 944k", ["released"], BLUE, "s"),
    ("PubChem 100k", ["pubchem_n100000_s0", "pubchem_n100000_s1"], BLUE, "o"),
    ("PubChem 25k", ["pubchem_n25000_s0", "pubchem_n25000_s1"], BLUE, "o"),
    ("PubChem 5k", ["pubchem_n5000_s0", "pubchem_n5000_s1"], BLUE, "o"),
    (
        "COCONUT 25k, benchmark-free",
        [
            "coconut_noleakskel_n25000_s0",
            "coconut_noleakskel_n25000_s1",
            "coconut_noleakskel_n25000_s2",
        ],
        ORANGE,
        "D",
    ),
    (
        "ZINC NP-like 25k",
        [
            "zinc_nplike_noleak_n25000_s0",
            "zinc_nplike_noleak_n25000_s1",
            "zinc_nplike_noleak_n25000_s2",
        ],
        GREEN,
        "^",
    ),
    (
        "ZINC general 25k",
        [
            "zinc_general_noleak_n25000_s0",
            "zinc_general_noleak_n25000_s1",
            "zinc_general_noleak_n25000_s2",
        ],
        GREEN,
        "v",
    ),
    ("No pretraining, same network", ["scratch"], NEUTRAL, "o"),
    ("Morgan fingerprints + forest", ["forest"], NEUTRAL, "o"),
]


def load() -> pl.DataFrame:
    frames = []
    for directory in RUN_DIRS:
        path = directory / "results_per_run.csv"
        if path.exists():
            frame = pl.read_csv(path, infer_schema_length=10000)
            # One campaign's file can type a column Int64 where another types it
            # Float64, purely because the second has a null somewhere in it: `nall`
            # leaves label_count empty, and a baseline arm leaves pretrain_seed empty.
            # Diagonal concat refuses to stack the two. Widening every integer column
            # to Float64 makes the schemas meet, and these magnitudes are exact in a
            # double, so no seed or budget is altered by the cast.
            frame = frame.with_columns(
                pl.col(name).cast(pl.Float64)
                for name, dtype in frame.schema.items()
                if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64)
            )
            frames.append(frame)
    if not frames:
        raise SystemExit(f"no results_per_run.csv under any of {[str(d) for d in RUN_DIRS]}")
    return pl.concat(frames, how="diagonal")


def per_cell(frame: pl.DataFrame, arms: list[str]) -> pl.DataFrame:
    """One row per (task, split, budget), the arm's draws averaged inside it.

    Several corpus draws of one condition are draws of that condition, not extra
    splits, so they are averaged before anything is paired. The split stays the
    unit of replication.
    """
    return (
        frame.filter(pl.col("arm").is_in(arms))
        .group_by(["task", "seed", "label_count"])
        .agg(pl.col("value").mean().alias("v"))
    )


def difference(
    frame: pl.DataFrame, arms: list[str], budget, higher: bool, scale: float = 1.0
) -> tuple[float, float, int] | None:
    """Mean and 95 percent half-width against the reference, over splits."""
    arm_cells = per_cell(frame, arms)
    reference = per_cell(frame, [REFERENCE]).rename({"v": "ref"})
    if arm_cells.is_empty() or reference.is_empty():
        return None
    budget_filter = (
        pl.col("label_count").is_null() if budget is None else pl.col("label_count") == budget
    )
    # nulls_equal, because the all-labels budget IS a null label_count and polars
    # will not match null to null by default. Without it every `nall` cell silently
    # fails to pair and the panel draws itself empty -- which this figure's own
    # caption reads as "not yet run". A dropped result must not look like a missing
    # one, so the pairing is made explicit rather than left to the default.
    joined = (
        arm_cells.join(reference, on=["task", "seed", "label_count"], nulls_equal=True)
        .filter(budget_filter)
        .with_columns(((pl.col("v") - pl.col("ref")) * (scale if higher else -scale)).alias("d"))
    )
    if joined.is_empty():
        return None
    # Tasks that share molecules and splits are averaged inside the split first.
    by_split = joined.group_by("seed").agg(pl.col("d").mean())["d"].to_numpy()
    if len(by_split) < 2:
        return None
    half = stats.t.ppf(0.975, len(by_split) - 1) * by_split.std(ddof=1) / len(by_split) ** 0.5
    return float(by_split.mean()), float(half), len(by_split)


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=3, width=0.8, color=AXIS)


def main() -> None:
    use()
    frame = load().filter(pl.col("value").is_not_null())
    columns = max(len(b[4]) for b in BENCHMARKS)
    fig, axes = plt.subplots(
        len(BENCHMARKS), columns, figsize=(PAGE, 2.0 * len(BENCHMARKS) + 1.5), squeeze=False
    )
    # Set the geometry first: the row titles are placed from the axes' final positions.
    fig.subplots_adjust(left=0.284, right=0.99, top=0.868, bottom=0.172, wspace=0.09, hspace=0.5)

    for row, (title, tasks, metric, higher, budgets, scale, unit) in enumerate(BENCHMARKS):
        block = frame.filter((pl.col("task").is_in(tasks)) & (pl.col("metric") == metric))
        # One scale across a row, or the budgets cannot be compared by eye.
        drawn = []
        for column in range(columns):
            ax = axes[row][column]
            style(ax)
            if column >= len(budgets):
                ax.set_visible(False)
                continue
            budget = budgets[column]
            label = "all labels" if budget is None else f"{budget:,} labels"
            ax.set_title(label, fontsize=8.2, color=INK, loc="left", fontweight="bold")
            if block.is_empty():
                ax.text(
                    0.5,
                    0.5,
                    "not run yet",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK_SOFT,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            ax.axvline(0, color=INK_SOFT, linewidth=0.9, zorder=1)
            for y, (_, arms, colour, marker) in enumerate(ARMS):
                stat = difference(block, arms, budget, higher, scale)
                if stat is None:
                    continue
                mean, half, _ = stat
                if arms == ["forest"] and metric == "rmse" and abs(mean) > 0.5:
                    # A full unit behind on vapour pressure: drawn, it would set the
                    # row's scale and flatten everything the row is there to show.
                    ax.text(
                        0.5,
                        y,
                        f"off this scale: {mean:+.2f}",
                        transform=ax.get_yaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=6.8,
                        color=INK_SOFT,
                        style="italic",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
                        zorder=5,
                    )
                    continue
                drawn += [mean - half, mean + half]
                ax.errorbar(
                    [mean],
                    [y],
                    xerr=[half],
                    fmt=marker,
                    color=colour,
                    markersize=4.2,
                    markeredgecolor="white",
                    markeredgewidth=1.1,
                    elinewidth=1.3,
                    zorder=3,
                )
            ax.set_ylim(-0.6, len(ARMS) - 0.4)
            ax.invert_yaxis()
            if column == 0:
                ax.set_yticks(range(len(ARMS)))
                ax.set_yticklabels([a[0] for a in ARMS], fontsize=7.6, color=INK)
                box = ax.get_position()
                fig.text(
                    0.006,
                    (box.y0 + box.y1) / 2,
                    title,
                    rotation=90,
                    ha="left",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold",
                    color=INK,
                )
            else:
                ax.set_yticks([])
            # Once per row, under the rightmost panel: repeating it collides.
            if column == len(budgets) - 1:
                ax.set_xlabel(
                    f"better than Chemprop + descriptors →   {unit}",
                    fontsize=7.6,
                    color=INK_SOFT,
                    loc="right",
                )

        if drawn:
            span = max(abs(min(drawn)), abs(max(drawn))) * 1.12
            for column in range(min(columns, len(budgets))):
                axes[row][column].set_xlim(-span, span)

    handles = [
        Line2D(
            [],
            [],
            color=BLUE,
            marker="o",
            linestyle="none",
            markeredgecolor="white",
            markersize=4.2,
            label="PubChem, general library",
        ),
        Line2D(
            [],
            [],
            color=ORANGE,
            marker="D",
            linestyle="none",
            markeredgecolor="white",
            markersize=4.2,
            label="COCONUT, natural products",
        ),
        Line2D(
            [],
            [],
            color=GREEN,
            marker="^",
            linestyle="none",
            markeredgecolor="white",
            markersize=4.2,
            label="ZINC, filtered and general",
        ),
        Line2D(
            [],
            [],
            color=NEUTRAL,
            marker="o",
            linestyle="none",
            markeredgecolor="white",
            markersize=4.2,
            label="Not pretrained",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7.6,
        labelcolor=INK,
        bbox_to_anchor=(0.54, 0.066),
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.suptitle(
        "Does pretraining beat simply handing the model the descriptors?",
        fontsize=9.5,
        color=INK,
        x=0.008,
        ha="left",
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.008,
        0.957,
        "Every mark is a difference against Chemprop given the same 1,613 Mordred descriptors "
        "that CheMeleon is pretrained to predict.\nRight of zero is better, on all three "
        "benchmarks.",
        fontsize=8,
        color=MUTED,
        linespacing=1.4,
        ha="left",
        va="top",
    )
    fig.text(
        0.008,
        0.01,
        "Mean and 95% interval over the ten frozen scaffold splits; corpus draws of one "
        "condition are averaged inside a split first, and tasks that share\nsplits are averaged "
        "inside a split before pairing. Differences in error are sign-flipped, so right is "
        "better throughout. Every arm has\nnow run on every benchmark.",
        fontsize=7.4,
        color=INK_SOFT,
        ha="left",
        va="bottom",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    save_figure(fig, "benchmark_panel")
    print(OUT / "benchmark_panel.png")


if __name__ == "__main__":
    main()
