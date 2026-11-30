"""Did a volatile-oriented pretraining corpus help on vapour pressure?

    .venv/bin/python scripts/plot_volatile_corpora.py

Eight panels: four label budgets, on the frozen scaffold splits along the top
and on the repaired splits along the bottom. Each mark is one pretrained model
minus two general PubChem models of the same size, paired over the ten splits,
with the sign flipped so that right of zero means the volatile corpus is
better. The grey band is how far apart two general PubChem models land on those
same splits: a mark inside it is indistinguishable from redrawing PubChem.

BOTH SPLITS ARE SHOWN ON PURPOSE. Of the thirty-two contrasts here exactly one
has an interval that excludes zero, and it is on the frozen splits, at the
smallest budget: PubChem volatile-like 10,000 at 100 labels, +0.244 +/- 0.098.
On the repaired splits the same contrast is +0.042 +/- 0.178. Showing only the
repaired half would be choosing the splits that give the tidier answer, and
showing only the frozen half would report a win that does not survive a fold
containing the benchmark's volatile end. So the figure shows both and lets the
disagreement be the result.

The eight panels share one x axis. They did not in the first version of this
figure, and letting each budget set its own scale made the 100-label panel,
which is the noisiest, look like the strongest: its interval ran to 0.5 while
the all-labels panel ran to 0.1, at the same apparent width.

A caveat this figure cannot draw, so it is stated in the caption: the volatile
arms have had the benchmark molecules removed and the general PubChem
references have not. `scripts/exposure_rescore.py` re-scores the contrasts on
test molecules that neither side's corpus contained and moves them by at most
0.02, so the gaps here are not an artefact of that asymmetry, but they are not
perfectly matched on it either.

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

# Two general draws per size: the same library, the same pipeline, no selection rule.
REFERENCE = {
    10000: ["pubchem_n10000_s0", "pubchem_n10000_s1"],
    25000: ["pubchem_n25000_s0", "pubchem_n25000_s1"],
    50000: ["pubchem_n50000_s0", "pubchem_n50000_s1"],
}
# (row label, size note, the arm, the size of its reference, colour, marker)
ARMS = [
    ("Pyrfume odorants", "8,319 molecules", "pyrfume_noleakskel_n8319_s0", 10000, PURPLE, "D"),
    (
        "PubChem, volatile-like",
        "10,000 molecules",
        "pubchem_volatilelike_noleakskel_n10000_s0",
        10000,
        PURPLE,
        "o",
    ),
    (
        "PubChem, volatile-like",
        "25,000 molecules",
        "pubchem_volatilelike_noleakskel_n25000_s0",
        25000,
        PURPLE,
        "s",
    ),
    (
        "PubChem, volatile-like",
        "50,000 molecules",
        "pubchem_volatilelike_noleakskel_n50000_s0",
        50000,
        PURPLE,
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


def main() -> None:
    use()
    fig, axes = plt.subplots(2, 4, figsize=(PAGE, 4.55), sharex=True)
    fig.subplots_adjust(left=0.255, right=0.99, top=0.80, bottom=0.17, wspace=0.11, hspace=0.42)

    span: list[float] = []
    splits = 0
    marks = iter("abcdefgh")
    for row, (_block, directory, task) in enumerate(SPLITS):
        frame = load(directory, task)
        for ax, (budget, name) in zip(axes[row], BUDGETS, strict=True):
            # The noise floor: two general PubChem draws of one size against each other.
            _, floor, splits = contrast(frame, REFERENCE[25000][:1], REFERENCE[25000][1:], budget)
            ax.axvspan(-abs(floor), abs(floor), color=BAND, lw=0, zorder=1)
            span += [-abs(floor), abs(floor)]
            for y, (_label, _size, arm, reference, colour, marker) in enumerate(ARMS):
                mean, half, _ = contrast(frame, [arm], REFERENCE[reference], budget)
                span += [mean - half, mean + half]
                ax.errorbar(
                    mean,
                    y,
                    xerr=half,
                    fmt=marker,
                    color=colour,
                    ms=4.5,
                    lw=1.3,
                    mec="white",
                    mew=0.6,
                    zorder=3,
                )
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
        for y, (label, size, _arm, _ref, _colour, _marker) in enumerate(ARMS):
            first.text(
                -0.035,
                y - 0.14,
                label,
                transform=first.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                color=INK,
            )
            first.text(
                -0.035,
                y + 0.17,
                size,
                transform=first.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.2,
                color=MUTED,
            )
        box = first.get_position()
        fig.text(
            0.016,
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
        0.62,
        0.105,
        "worse  ←    difference in RMSE against general PubChem of the same size, "
        "log10 mmHg    → better",
        fontsize=8,
        color=MUTED,
        ha="center",
        va="center",
    )

    title(
        fig,
        "The one apparent win from a volatile corpus does not survive repairing the splits",
        "Vapour pressure, 2,368 molecules: the same models scored on two families of splits. "
        "One interval of the thirty-two excludes zero,\nvolatile-like 10,000 at 100 labels on "
        "the frozen splits. On the repaired splits nothing is distinguishable from redrawing "
        "PubChem.",
        y=0.99,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=GREY, marker="o", ms=4.5, lw=1.3, label="mean, 95% interval"),
            Line2D([], [], color=BAND, lw=6, label="noise floor: two general PubChem draws"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.62, 0.035),
        ncol=2,
        fontsize=7.8,
        handlelength=2.0,
        columnspacing=2.0,
    )
    note(
        fig,
        f"Paired over the {splits} splits. One pretrained model per row; the reference is two "
        "general PubChem draws of the same size.",
        x=0.008,
        y=0.012,
    )
    caption = (
        "No corpus selected for volatility improved on a general PubChem corpus of the same "
        "size, on either family of splits. Each mark is one pretrained model minus two general "
        f"PubChem draws of the same size, paired over the {splits} splits, with the sign of the "
        "error flipped so that right of zero means the volatile corpus is better. Bars are 95% "
        "Student-t intervals over splits. The grey band is the noise floor: the same interval "
        "computed between two general PubChem draws, which differ only in the molecules each "
        "took, so a mark inside the band is a difference the design cannot resolve. Panels (a) "
        "to (d) use the frozen Murcko-scaffold splits and (e) to (h) the repaired splits, in "
        "which scaffold groups larger than half a test fold are broken into Butina clusters at "
        "a Tanimoto cut-off of 0.6; the frozen splits never place a ring-free molecule in a "
        "test fold, and those are 47% of this benchmark and its volatile end. Exactly one of "
        "the thirty-two intervals excludes zero, PubChem volatile-like 10,000 at 100 labels on "
        "the frozen splits at +0.244 +/- 0.098, and the same contrast on the repaired splits is "
        "+0.042 +/- 0.178; both are shown rather than the tidier one. All panels share one x "
        "axis. Pyrfume is compared against the 10,000-molecule reference, the nearest size "
        "available to its 8,319 molecules. One asymmetry remains and is not corrected here: the "
        "volatile arms have had the benchmark molecules removed and the general references have "
        "not. Re-scoring every contrast on the test molecules that neither side's corpus "
        "contained (scripts/exposure_rescore.py) moves them by at most 0.02, which is smaller "
        "than every interval drawn."
    )
    print(save(fig, "volatile_corpora", caption=caption))


if __name__ == "__main__":
    main()
