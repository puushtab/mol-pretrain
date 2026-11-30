"""Did a volatile-oriented pretraining corpus help on vapour pressure?

    .venv/bin/python scripts/plot_volatile_corpora.py

Eight panels: four label budgets, on the frozen scaffold splits along the top
and on the repaired splits along the bottom. Each filled mark is a volatile
corpus minus general PubChem of the same size, paired over the ten splits, with
the sign flipped so that right of zero means the volatile corpus is better.
Where a corpus has three pretrained models they are averaged inside a split,
and each is also drawn as an open mark. The grey band is how far apart two
general PubChem models land on those same splits: a mark inside it is
indistinguishable from redrawing PubChem.

BOTH SPLITS ARE SHOWN ON PURPOSE. Every interval that excludes zero is at the
smallest budget, and the two families of splits do not agree on which ones do:
several corpora lead on the frozen splits and fewer still do once the test
folds contain the benchmark's ring-free, volatile end. Showing only the
repaired half would be choosing the splits that give the tidier answer, and
showing only the frozen half would report wins that do not survive. So the
figure shows both, and the title and the caption are written from the
intervals at run time, never by hand: a new model cannot leave them claiming
something the panels no longer show.

The eight panels share one x axis. They did not in the first version of this
figure, and letting each budget set its own scale made the 100-label panel,
which is the noisiest, look like the strongest.

The reference is the best control available at each size: at 25,000 molecules
the general PubChem draws with the benchmark molecules removed, built the way
the volatile arms were; at 10,000 and 50,000, where no such draw was
pretrained, the plain general draws. `scripts/exposure_rescore.py` measured
that difference at no more than 0.02.

Writes docs/figures/volatile_corpora.{pdf,png}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402  # noqa: E402
    BAND,
    GREY,
    INK,
    MUTED,
    PAGE,
    PURPLE,
    note,
    save,
    title,
    use,
)
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# General PubChem of the same size. Benchmark-free at 25,000, where it exists.
REFERENCE = {
    10000: ["pubchem_n10000_s0", "pubchem_n10000_s1"],
    25000: [f"pubchem_noleak_n25000_s{i}" for i in range(3)],
    50000: ["pubchem_n50000_s0", "pubchem_n50000_s1"],
}
# (row label, size, short name for the title, its models, size of its reference, marker)
ARMS = [
    ("Pyrfume odorants", "8,319", "Pyrfume", ["pyrfume_noleakskel_n8319_s0"], 10000, "D"),
    (
        "PubChem, volatile-like",
        "10,000",
        "volatile-like 10k",
        ["pubchem_volatilelike_noleakskel_n10000_s0"],
        10000,
        "s",
    ),
    (
        "PubChem, volatile-like",
        "25,000",
        "volatile-like 25k",
        [f"pubchem_volatilelike_noleakskel_n25000_s{i}" for i in range(3)],
        25000,
        "s",
    ),
    (
        "PubChem, volatile-like",
        "50,000",
        "volatile-like 50k",
        ["pubchem_volatilelike_noleakskel_n50000_s0"],
        50000,
        "s",
    ),
    (
        "PubChem, lowest boiling point",
        "25,000",
        "boiling point 25k",
        [f"pubchem_joback_noleakskel_n25000_s{i}" for i in range(3)],
        25000,
        "^",
    ),
]
BUDGETS = [(100.0, "100 labels"), (500.0, "500 labels"), (1000.0, "1,000 labels"), (-1.0, "all")]
# (row-block label, run directory, task) - the same molecules and labels, split two ways.
SPLITS = [
    ("Frozen scaffold splits", "finetune_bench", "vapor_pressure"),
    ("Repaired splits", "finetune_vp_clustered", "vapor_pressure_clustered"),
]


def load(directory: str, task: str) -> pl.DataFrame:
    path = ROOT / "runs" / directory / "results_per_run.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; score that directory with scripts/evaluate.py first")
    frame = pl.read_csv(path, infer_schema_length=100000)
    return frame.filter(pl.col("task") == task).with_columns(
        pl.col("label_count").fill_null(-1.0).alias("budget")
    )


def per_split(frame: pl.DataFrame, arms: list[str], budget: float) -> pl.DataFrame:
    """One row per split: the arm's models averaged inside the split."""
    return (
        frame.filter(pl.col("arm").is_in(arms) & (pl.col("budget") == budget))
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def contrast(frame, arms_a, arms_b, budget) -> tuple[float, float, int]:
    """a minus b, negated because RMSE is lower-is-better, over the paired splits."""
    joined = per_split(frame, arms_a, budget).join(
        per_split(frame, arms_b, budget), on="seed", suffix="_b"
    )
    values = ((joined["v"] - joined["v_b"]) * -1.0).to_numpy()
    n = len(values)
    if n < 2:
        raise SystemExit(f"only {n} split(s) for {arms_a} at budget {budget}")
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def listed(found: list[tuple[str, str]]) -> str:
    """'a, b and c at 100 labels; d at 500 labels', or 'none'."""
    if not found:
        return "none"
    parts = []
    for budget in dict.fromkeys(b for _n, b in found):
        names = [n for n, b in found if b == budget]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        parts.append(f"{joined} at {budget}")
    return "; ".join(parts)


def main() -> None:
    use()
    fig, axes = plt.subplots(2, 4, figsize=(PAGE, 5.3), sharex=True)
    fig.subplots_adjust(left=0.262, right=0.99, top=0.825, bottom=0.155, wspace=0.11, hspace=0.36)

    span: list[float] = []
    splits = 0
    marks = iter("abcdefgh")
    above = {block: [] for block, _d, _t in SPLITS}
    below = {block: [] for block, _d, _t in SPLITS}
    lines: list[str] = []
    for row, (block, directory, task) in enumerate(SPLITS):
        frame = load(directory, task)
        scored = set(frame["arm"].unique().to_list())
        for ax, (budget, name) in zip(axes[row], BUDGETS, strict=True):
            # The noise floor: two general PubChem draws of one size against each other.
            _, floor, splits = contrast(frame, REFERENCE[25000][:1], REFERENCE[25000][1:2], budget)
            ax.axvspan(-abs(floor), abs(floor), color=BAND, lw=0, zorder=1)
            span += [-abs(floor), abs(floor)]
            for y, (_label, _size, short, models, reference, marker) in enumerate(ARMS):
                missing = [m for m in models if m not in scored]
                if missing:
                    raise SystemExit(f"{directory} has no scores for {missing}; score it first")
                mean, half, _ = contrast(frame, models, REFERENCE[reference], budget)
                span += [mean - half, mean + half]
                if len(models) > 1:
                    singles = [
                        contrast(frame, [m], REFERENCE[reference], budget)[0] for m in models
                    ]
                    ax.scatter(
                        singles,
                        [y] * len(singles),
                        s=12,
                        marker=marker,
                        facecolor="white",
                        edgecolor=PURPLE,
                        linewidth=0.7,
                        zorder=3,
                    )
                ax.errorbar(
                    mean,
                    y,
                    xerr=half,
                    fmt=marker,
                    color=PURPLE,
                    ms=4.5,
                    lw=1.3,
                    mec="white",
                    mew=0.6,
                    zorder=4,
                )
                if abs(mean) > half:
                    (above if mean > 0 else below)[block].append((short, name))
                    lines.append(f"{block}, {short}, {name}: {mean:+.3f} +/- {half:.3f}")
            ax.axvline(0, color=INK, lw=0.9, zorder=2)
            ax.set_ylim(len(ARMS) - 0.5, -0.5)
            ax.set_yticks(range(len(ARMS)))
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
            ax.locator_params(axis="x", nbins=4)
            thin_grid(ax)
            ax.set_title(f"({next(marks)}) {name}", loc="left", pad=5, color=INK, fontweight="bold")

    pad = (max(span) - min(span)) * 0.09
    axes[0][0].set_xlim(min(span) - pad, max(span) + pad)
    for row, (block, _directory, _task) in enumerate(SPLITS):
        first = axes[row][0]
        for y, (label, size, _short, models, _ref, _marker) in enumerate(ARMS):
            count = "1 model" if len(models) == 1 else f"{len(models)} models"
            first.text(
                -0.035,
                y - 0.16,
                label,
                transform=first.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                color=INK,
            )
            first.text(
                -0.035,
                y + 0.2,
                f"{size} molecules · {count}",
                transform=first.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.9,
                color=MUTED,
            )
        box = first.get_position()
        fig.text(
            0.012,
            (box.y0 + box.y1) / 2,
            block,
            rotation=90,
            ha="left",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=INK,
        )
    fig.text(
        0.626,
        0.092,
        "worse  ←    difference in RMSE against general PubChem of the same size, "
        "log10 mmHg    → better",
        fontsize=8,
        color=MUTED,
        ha="center",
        va="center",
    )

    frozen, repaired = (above[block] for block, _d, _t in SPLITS)
    total = len(ARMS) * len(BUDGETS)
    budgets_with_wins = {b for _n, b in frozen + repaired}
    against = sum(len(v) for v in below.values())
    only_smallest = budgets_with_wins == {BUDGETS[0][1]}
    if not frozen and not repaired:
        headline = "No volatile corpus beats general PubChem, on either family of splits"
    elif only_smallest:
        headline = (
            f"At {BUDGETS[0][1]}, {len(frozen)} of {len(ARMS)} volatile corpora lead on the "
            f"frozen splits and {len(repaired)} on the repaired ones"
        )
    else:
        headline = (
            f"{len(frozen)} of {total} comparisons favour a volatile corpus on the frozen splits, "
            f"{len(repaired)} of {total} on the repaired ones"
        )
    if only_smallest and against == 0:
        second = (
            f"From {BUDGETS[1][1]} up, no interval excludes zero in either direction. "
            "The same models are scored on both families of splits."
        )
    else:
        second = (
            f"Intervals below zero: {against}. The same models are scored on both families "
            "of splits."
        )
    title(
        fig,
        headline,
        f"Frozen: {listed(frozen)}. Repaired: {listed(repaired)}.\n" + second,
        y=0.99,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=GREY, marker="o", ms=4.5, lw=1.3, label="mean, 95% interval"),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=GREY,
                mew=0.7,
                ms=3.6,
                label="one pretrained model",
            ),
            Line2D([], [], color=BAND, lw=6, label="noise floor: two general PubChem draws"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.626, 0.03),
        ncol=3,
        fontsize=7.8,
        handlelength=2.0,
        columnspacing=2.0,
    )
    note(
        fig,
        f"Vapour pressure, 2,368 molecules, paired over the {splits} splits. Reference: general "
        "PubChem of the same size, benchmark-free at 25,000.",
        x=0.008,
        y=0.008,
    )
    caption = (
        "Corpora selected for volatility against general PubChem of the same size, on two "
        "families of splits. Each filled mark is a volatile corpus minus the general corpus, "
        f"paired over the {splits} splits, with the sign of the error flipped so that right of "
        "zero means the volatile corpus is better; bars are 95% Student-t intervals over "
        "splits, and open marks are the individual pretrained models where a corpus has three. "
        "The grey band is the noise floor: the same interval computed between two general "
        "PubChem draws, which differ only in the molecules each took. Panels (a) to (d) use the "
        "frozen Murcko-scaffold splits and (e) to (h) the repaired splits, in which scaffold "
        "groups larger than half a test fold are broken into Butina clusters at a Tanimoto "
        "cut-off of 0.6; the frozen splits never place a ring-free molecule in a test fold, and "
        "those are 47% of this benchmark and its volatile end. Intervals that exclude zero in "
        f"favour of a volatile corpus, frozen splits: {listed(frozen)}. Repaired splits: "
        f"{listed(repaired)}. Intervals that exclude zero against one: {against}. "
        + " ".join(line + "." for line in lines)
        + " The smallest budget is the one the audit found least reliable: a model is selected "
        "on twelve validation molecules. All panels share one x axis. Pyrfume is compared "
        "against the 10,000-molecule reference, the nearest size available to its 8,319 "
        "molecules. The 25,000-molecule reference is the benchmark-free general draw; at "
        "10,000 and 50,000 the plain general draws are used, a difference measured at no more "
        "than 0.02 (scripts/exposure_rescore.py)."
    )
    print(save(fig, "volatile_corpora", caption=caption))
    for line in lines:
        print("  excludes zero:", line)


if __name__ == "__main__":
    main()
