"""Does pretraining help, and does the corpus it used matter? One figure.

    .venv/bin/python scripts/plot_corpus_effect.py

Three panels on one scale with one meaning: how much a corpus improves on the
SAME network with no pretraining, paired over the ten frozen splits. Zero is
"pretraining bought nothing", and right is better on all three benchmarks even
though one is an AUROC and two are errors, because the sign of an error is
flipped. Reading across a row therefore asks one question three times.

Every arm here is benchmark-free, the PubChem reference included: a corpus is
compared against PubChem draws from which the benchmark molecules were removed
by the same rule, so a difference between two rows is a difference of
composition and not of exposure.

Three things are drawn per row. The open marks are the individual pretrained
models, so the spread between them is visible rather than averaged away. The
filled mark is their mean with a 95 per cent interval over the ten splits,
models averaged inside a split before pairing. The grey band is the noise
floor: the same interval computed for two draws of ONE corpus, which differ
only by the molecules the draw happened to take. A mark inside that band is a
difference the design cannot resolve.

Vapour pressure uses the repaired splits (vapor_pressure_clustered). The frozen
scaffold splits never put a ring-free molecule in a test fold, and those are 47
per cent of that benchmark and its volatile end. Biological origin and PTP1B
keep their own splits, which the November audit found sound.

Writes docs/figures/corpus_effect.{pdf,png}.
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
    BLUE,
    GREEN,
    GREY,
    INK,
    MUTED,
    PAGE,
    VERMILLION,
    note,
    save,
    title,
    use,
)
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# (row label, what it is, the pretrained models, colour, marker)
CORPORA = [
    (
        "PubChem",
        "general library",
        [f"pubchem_noleak_n25000_s{i}" for i in range(3)],
        BLUE,
        "o",
    ),
    (
        "COCONUT",
        "natural products",
        [f"coconut_noleakskel_n25000_s{i}" for i in range(3)],
        VERMILLION,
        "D",
    ),
    (
        "ZINC",
        "natural-product-like",
        [f"zinc_nplike_noleak_n25000_s{i}" for i in range(3)],
        GREEN,
        "^",
    ),
    (
        "ZINC",
        "general",
        [f"zinc_general_noleak_n25000_s{i}" for i in range(3)],
        GREEN,
        "v",
    ),
]
# The two draws whose difference defines the noise floor: one corpus, two draws.
FLOOR_PAIR = ("pubchem_noleak_n25000_s0", "pubchem_noleak_n25000_s1")
# (panel title, what the benchmark is, run directory, tasks, budget, higher is better, unit)
PANELS = [
    (
        "Biological origin",
        "60,170 natural products, 5,000 labels",
        "finetune_a19",
        ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        5000.0,
        True,
        "AUROC, points",
    ),
    (
        "PTP1B inhibition",
        "457 natural products, all labels",
        "finetune_bench",
        ["ptp1b"],
        -1.0,
        False,
        "RMSE, potency units",
    ),
    (
        "Vapour pressure",
        "2,368 molecules, all labels",
        "finetune_vp_clustered",
        ["vapor_pressure_clustered"],
        -1.0,
        False,
        "RMSE, log10 mmHg",
    ),
]


def load(directory: str) -> pl.DataFrame:
    path = ROOT / "runs" / directory / "results_per_run.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; score that directory with scripts/evaluate.py first")
    frame = pl.read_csv(path, infer_schema_length=100000)
    return frame.with_columns(pl.col("label_count").fill_null(-1.0).alias("budget"))


def per_split(frame, arms, tasks, budget) -> pl.DataFrame:
    """One value per split: models averaged inside it, then tasks averaged inside it."""
    return (
        frame.filter(
            pl.col("arm").is_in(arms) & pl.col("task").is_in(tasks) & (pl.col("budget") == budget)
        )
        .group_by(["task", "seed"])
        .agg(pl.col("value").mean())
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def paired(frame, arms, against, tasks, budget, sign) -> tuple[float, float, int]:
    """Mean difference and 95% half-width, paired split by split."""
    joined = per_split(frame, arms, tasks, budget).join(
        per_split(frame, against, tasks, budget), on="seed", suffix="_b"
    )
    values = ((joined["v"] - joined["v_b"]) * sign).to_numpy()
    n = len(values)
    if n < 2:
        raise SystemExit(f"only {n} split(s) for {arms} in {tasks}; cannot form an interval")
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def main() -> None:
    use()
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.35))
    fig.subplots_adjust(left=0.175, right=0.988, top=0.735, bottom=0.295, wspace=0.19)
    splits_seen = set()

    for mark, ax, (name, what, directory, tasks, budget, higher, unit) in zip(
        "abc", axes, PANELS, strict=True
    ):
        frame = load(directory)
        # AUROC is read in points; an error is sign-flipped so that right is better.
        sign = 100.0 if higher else -1.0

        _, floor, n = paired(frame, [FLOOR_PAIR[0]], [FLOOR_PAIR[1]], tasks, budget, abs(sign))
        reference, _, _ = paired(frame, ["chemprop_descriptors"], ["scratch"], tasks, budget, sign)
        splits_seen.add(n)

        span = [reference, -floor, floor]
        for y, (_label, _sub, arms, colour, marker) in enumerate(CORPORA):
            singles = [paired(frame, [a], ["scratch"], tasks, budget, sign)[0] for a in arms]
            mean, half, _ = paired(frame, arms, ["scratch"], tasks, budget, sign)
            span += [*singles, mean - half, mean + half]
            ax.scatter(
                singles,
                [y] * len(singles),
                s=18,
                marker=marker,
                facecolor="white",
                edgecolor=colour,
                linewidth=0.8,
                zorder=3,
            )
            ax.errorbar(
                mean,
                y,
                xerr=half,
                fmt=marker,
                color=colour,
                ms=5,
                lw=1.4,
                capsize=0,
                mec="white",
                mew=0.7,
                zorder=4,
            )

        ax.axvspan(-floor, floor, color=BAND, lw=0, zorder=1)
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        ax.axvline(reference, color=GREY, lw=0.9, ls=(0, (4, 2.5)), zorder=2)

        low, high = min(span), max(span)
        pad = (high - low) * 0.12
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(len(CORPORA) - 0.45, -0.55)
        ax.set_yticks(range(len(CORPORA)))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=5)
        thin_grid(ax)
        ax.set_title(f"({mark}) {name}", loc="left", pad=11.5, color=INK, fontweight="bold")
        ax.text(0, 1.02, what, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom")
        ax.set_xlabel(f"difference in {unit}", fontsize=8, color=MUTED, labelpad=4)

    for y, (name, what, _arms, _colour, _marker) in enumerate(CORPORA):
        axes[0].text(
            -0.03,
            y - 0.14,
            name,
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.6,
            color=INK,
        )
        axes[0].text(
            -0.03,
            y + 0.17,
            what,
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.4,
            color=MUTED,
        )

    title(
        fig,
        "Pretraining helps on every benchmark; the corpus it used does not change that",
        "Each corpus against the same network with no pretraining; right is better in all three "
        "panels.\nEvery corpus is benchmark-free, the PubChem reference included.",
        y=0.99,
    )
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec=GREY,
            mew=0.8,
            ms=4,
            label="one pretrained model",
        ),
        Line2D([], [], color=GREY, marker="o", ms=4.5, lw=1.4, label="mean of 3, 95% interval"),
        Line2D([], [], color=BAND, lw=6, label="noise floor"),
        Line2D([], [], color=GREY, lw=1.0, ls=(0, (3.5, 2)), label="Chemprop + descriptors"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.112),
        ncol=4,
        fontsize=7.8,
        handlelength=2.0,
        columnspacing=1.7,
    )
    splits = splits_seen.pop() if len(splits_seen) == 1 else min(splits_seen)
    note(
        fig,
        f"95% Student-t intervals over the {splits} frozen Murcko-scaffold splits. The noise "
        "floor is the same interval computed for two draws of one corpus.\n"
        "Vapour pressure uses the repaired splits, because the frozen ones never place a "
        "ring-free molecule in a test fold.",
        y=0.018,
    )
    caption = (
        "Pretraining improves on the untrained network on all three benchmarks, and no corpus "
        f"separates from the others. Each row is a pretraining corpus of {25000:,} molecules, "
        "scored as the difference against the same architecture trained from scratch and paired "
        f"split by split over the {splits} frozen Murcko-scaffold splits that every arm shares. "
        "Open marks are the three independently pretrained models of that corpus; the filled "
        "mark is their mean, with a 95% Student-t interval over splits after averaging the three "
        "draws inside each split. The grey band is the noise floor: the same interval computed "
        "between two draws of a single corpus, which differ only in which molecules the draw "
        "took, so a mark inside the band is a difference the design cannot resolve. The dashed "
        "line is Chemprop given the 1,613 Mordred descriptors that CheMeleon is pretrained to "
        "predict, scored the same way. Every corpus, the PubChem reference included, has had the "
        "benchmark molecules removed, so a difference between rows is a difference of "
        "composition rather than of exposure. Differences in error are sign-flipped so that "
        "right is better in all three panels. (a) and (b) use their own frozen scaffold splits. "
        "(c) uses the repaired splits, in which scaffold groups larger than half a test fold are "
        "broken into Butina clusters at a Tanimoto cut-off of 0.6, because the frozen scaffold "
        "splits never place a ring-free molecule in a test fold and those are 47% of that "
        "benchmark."
    )
    print(save(fig, "corpus_effect", caption=caption))


if __name__ == "__main__":
    main()
