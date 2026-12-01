"""Raw scores of every pretrained model beside Chemprop + descriptors.

    .venv/bin/python scripts/plot_raw_scores.py

The slide versions of the main results. No figure here shows a gain, and none
uses the untrained network as its reference. Each panel is a benchmark, the
label budget runs along the bottom, every line is the raw score of one kind of
model in its own colour, and the black dashed line is Chemprop given the 1,613
Mordred descriptors: the model the pretrained ones have to beat.

Raw scores hide one thing, and the markers put it back. The bars are the spread
of a mean over ten splits, which every model shares, so they overlap even where
one model is reliably ahead of another. A FILLED marker therefore means that
this model's paired difference against Chemprop + descriptors, split by split,
has a 95% interval that excludes zero; an OPEN marker means it does not. The
test is on the page without a second figure.

    raw_corpora     the four 25,000-molecule corpora on the three benchmarks
    raw_volatile    the volatile-selected corpora on vapour pressure, on the
                    frozen and on the repaired splits
    raw_baselines   general-PubChem pretraining beside the other baselines

raw_final is 1.5 times the page width, and each of its panels shows twice
the x range autoscaling picks (zoom_out), so small gaps are not blown up.

Writes docs/figures/raw_*.{pdf,png}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402  # noqa: E402
    BLUE,
    GREEN,
    INK,
    MUTED,
    PAGE,
    PURPLE,
    VERMILLION,
    note,
    save,
    title,
    use,
    zoom_out,
)
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "chemprop_descriptors"
# Two more hues from Okabe and Ito, for models that are not one of the four corpora.
ORANGE, SKY, OLIVE = "#E69F00", "#56B4E9", "#7A6A00"


def draws(stem: str, n: int = 3) -> list[str]:
    return [f"{stem}_s{i}" for i in range(n)]


PUBCHEM = draws("pubchem_noleak_n25000")
# (key, panel title, run directory, tasks, metric, budgets, unit)
BENCH = {
    "origin": (
        "Biological origin",
        "finetune_a19",
        ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        "auroc",
        [100.0, 500.0, 1000.0, 5000.0],
        "AUROC · higher is better",
    ),
    "ptp1b": (
        "PTP1B inhibition",
        "finetune_bench",
        ["ptp1b"],
        "rmse",
        [50.0, 100.0, -1.0],
        "RMSE · lower is better",
    ),
    "vp": (
        "Vapour pressure, frozen",
        "finetune_bench",
        ["vapor_pressure"],
        "rmse",
        [100.0, 500.0, 1000.0, -1.0],
        "RMSE · lower is better",
    ),
    "vpc": (
        "Vapour pressure, repaired",
        "finetune_vp_clustered",
        ["vapor_pressure_clustered"],
        "rmse",
        [100.0, 500.0, 1000.0, -1.0],
        "RMSE · lower is better",
    ),
}
# (arms, legend label, colour, marker)
CORPORA = [
    (PUBCHEM, "PubChem, general", BLUE, "o"),
    (draws("coconut_noleakskel_n25000"), "COCONUT, natural products", VERMILLION, "D"),
    (draws("zinc_nplike_noleak_n25000"), "ZINC, natural-product-like", GREEN, "^"),
    (draws("zinc_general_noleak_n25000"), "ZINC, general", OLIVE, "v"),
]
VOLATILE = [
    (PUBCHEM, "PubChem, general (25,000)", BLUE, "o"),
    (["pyrfume_noleakskel_n8319_s0"], "Pyrfume odorants (8,319)", PURPLE, "D"),
    (
        draws("pubchem_volatilelike_noleakskel_n25000"),
        "PubChem, volatile-like (25,000)",
        ORANGE,
        "s",
    ),
    (draws("pubchem_joback_noleakskel_n25000"), "PubChem, lowest boiling point (25,000)", SKY, "^"),
]
BASELINES = [
    (PUBCHEM, "CheMeleon pretrained on PubChem", BLUE, "o"),
    (["scratch_descriptors"], "same network + descriptors, untrained", SKY, "s"),
    (["chemprop"], "Chemprop", ORANGE, "v"),
    (["forest_trainonly"], "random forest, Morgan fingerprints", GREEN, "^"),
]
OFF_SCALE = {("vpc", "forest_trainonly"), ("vp", "forest_trainonly")}


def load(directory: str, tasks: list[str], metric: str) -> pl.DataFrame:
    path = ROOT / "runs" / directory / "results_per_run.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; score that directory with scripts/evaluate.py first")
    frame = pl.read_csv(path, infer_schema_length=100000)
    return frame.filter(pl.col("task").is_in(tasks) & (pl.col("metric") == metric)).with_columns(
        pl.col("label_count").cast(pl.Float64).fill_null(-1.0).alias("budget")
    )


def per_split(frame: pl.DataFrame, arms: list[str], budget: float) -> pl.DataFrame:
    """One value per split: models averaged inside it, then tasks averaged inside it."""
    return (
        frame.filter(pl.col("arm").is_in(arms) & (pl.col("budget") == budget))
        .group_by(["task", "seed"])
        .agg(pl.col("value").mean())
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def interval(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


def raw(frame, arms, budget) -> tuple[float, float]:
    return interval(per_split(frame, arms, budget)["v"].to_numpy())


def beats(frame, arms, budget, higher) -> int:
    """+1 if arms is reliably better than the reference on paired splits, -1 if worse, else 0."""
    joined = per_split(frame, arms, budget).join(
        per_split(frame, [REFERENCE], budget), on="seed", suffix="_r"
    )
    mean, half = interval(((joined["v"] - joined["v_r"]) * (1.0 if higher else -1.0)).to_numpy())
    if not np.isfinite(mean) or abs(mean) <= half:
        return 0
    return 1 if mean > 0 else -1


def panel(ax, key: str, series, mark: str, tally: dict) -> int:
    name, directory, tasks, metric, budgets, unit = BENCH[key]
    frame = load(directory, tasks, metric)
    higher = metric == "auroc"
    xs = np.arange(len(budgets))
    everything = [*series, ([REFERENCE], "Chemprop + descriptors", INK, "X")]
    offsets = np.linspace(-0.24, 0.24, len(everything))
    splits = 0
    for offset, (arms, label, colour, marker) in zip(offsets, everything, strict=True):
        stat = [raw(frame, arms, b) for b in budgets]
        means, halves = np.array([s[0] for s in stat]), np.array([s[1] for s in stat])
        splits = max(splits, per_split(frame, arms, budgets[-1]).height)
        if (key, arms[0]) in OFF_SCALE:
            ax.text(
                0.97,
                0.97,
                f"{label.split(',')[0]}: {means.min():.1f} to {means.max():.1f},\noff this scale",
                transform=ax.transAxes,
                fontsize=7,
                color=colour,
                va="top",
                ha="right",
                linespacing=1.35,
            )
            continue
        reference = arms == [REFERENCE]
        ax.plot(
            xs + offset,
            means,
            color=colour,
            lw=2.0 if reference else 1.4,
            ls=(0, (4, 2)) if reference else "-",
            zorder=5 if reference else 3,
        )
        ax.errorbar(
            xs + offset, means, yerr=halves, fmt="none", ecolor=colour, elinewidth=0.9, zorder=4
        )
        for x, mean, budget in zip(xs + offset, means, budgets, strict=True):
            verdict = 0 if reference else beats(frame, arms, budget, higher)
            if not reference:
                tally.setdefault(label, []).append(verdict)
            ax.plot(
                [x],
                [mean],
                marker=marker,
                ms=5.2,
                ls="none",
                zorder=6,
                mfc=colour if (reference or verdict != 0) else "white",
                mec=colour,
                mew=1.1,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(["all" if b < 0 else f"{int(b):,}" for b in budgets])
    ax.set_xlim(-0.55, len(budgets) - 0.45)
    ax.set_xlabel("labels used to fine-tune", fontsize=7.6, color=MUTED, labelpad=2)
    thin_grid(ax, axis="y")
    ax.set_title(f"({mark}) {name}", loc="left", pad=13, color=INK, fontweight="bold", fontsize=8.8)
    ax.text(0, 1.025, unit, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom")
    return splits


def figure(stem: str, keys: list[str], series, headline: str, lead: str, extra: str = "") -> None:
    fig, axes = plt.subplots(1, len(keys), figsize=(PAGE, 4.5))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.785, bottom=0.31, wspace=0.26)
    tally: dict = {}
    splits = max(
        panel(ax, key, series, mark, tally)
        for mark, ax, key in zip("abcd"[: len(keys)], axes, keys, strict=True)
    )
    ahead = sum(v == 1 for votes in tally.values() for v in votes)
    behind = sum(v == -1 for votes in tally.values() for v in votes)
    total = sum(len(votes) for votes in tally.values())
    title(
        fig,
        headline,
        f"{lead}{ahead} of {total} points are reliably better than Chemprop + descriptors, "
        f"{behind} reliably worse.\nFilled marker: the paired difference against "
        "Chemprop + descriptors excludes zero. Open marker: it does not.",
        y=0.99,
    )
    handles = [
        Line2D([], [], color=c, marker=m, lw=1.4, ms=5, mfc=c, mec=c, label=label)
        for _a, label, c, m in series
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=INK,
            marker="X",
            lw=2.0,
            ls=(0, (4, 2)),
            ms=5,
            label="Chemprop + descriptors",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.085),
        ncol=3,
        fontsize=7.8,
        handlelength=2.8,
        columnspacing=1.8,
    )
    note(
        fig,
        f"Mean over the {splits} splits; bars are the 95% interval of that mean, a spread every "
        "model shares, so overlapping bars are not a tie.\nModels of one corpus are averaged "
        "inside a split. PTP1B in potency units, vapour pressure in log10 mmHg." + extra,
        y=0.012,
    )
    caption = (
        f"{headline}. Raw scores by number of labels used for fine-tuning; each point is the "
        f"mean over the {splits} splits, with models pretrained on draws of one corpus averaged "
        "inside a split, and each bar is the 95% Student-t interval of that mean. The dashed "
        "black line is Chemprop given the 1,613 Mordred descriptors CheMeleon is pretrained to "
        "predict. A filled marker means the paired difference between that model and Chemprop + "
        "descriptors, split by split, has a 95% interval that excludes zero; an open marker "
        f"means it does not. Of {total} points, {ahead} are reliably better and {behind} "
        "reliably worse." + extra
    )
    print(save(fig, stem, caption=caption))
    for label, votes in tally.items():
        print(f"  {label:<44} better {votes.count(1)}, worse {votes.count(-1)}, of {len(votes)}")


RED = "#A3262A"
# RMSE of always predicting the mean training label, from the frozen splits.
# Written by scripts/plot_baselines.py (mean_predictor) and read here.
_AVERAGE_FILE = ROOT / "docs" / "results" / "per-run" / "mean-predictor.json"
AVERAGE = json.loads(_AVERAGE_FILE.read_text()) if _AVERAGE_FILE.exists() else {}

NAVY = "#003A5D"
# The row labels carry the number of molecules each model was pretrained on.
FINAL = [
    (["released"], "Released · PubChem, 944k", NAVY, "s"),
    (PUBCHEM, "PubChem, general · 25k", BLUE, "o"),
    (draws("coconut_noleakskel_n25000"), "COCONUT, natural products · 25k", VERMILLION, "D"),
    (draws("zinc_nplike_noleak_n25000"), "ZINC, natural-product-like · 25k", GREEN, "^"),
    (draws("zinc_general_noleak_n25000"), "ZINC, general · 25k", OLIVE, "v"),
    (["pyrfume_noleakskel_n8319_s0"], "Pyrfume odorants · 8.3k", PURPLE, "D"),
    (
        draws("pubchem_volatilelike_noleakskel_n25000"),
        "PubChem, volatile-like · 25k",
        ORANGE,
        "s",
    ),
    (
        draws("pubchem_joback_noleakskel_n25000"),
        "PubChem, lowest boiling point · 25k",
        SKY,
        "^",
    ),
]


def final_figure() -> None:
    """One score per model, at the largest label budget, beside Chemprop + descriptors."""
    keys = ["origin", "vpc", "ptp1b"]
    # 1.5 times the page width; the row-label column keeps its 2.3 inches and the
    # panels take all the extra room.
    width = 1.5 * PAGE
    fig, axes = plt.subplots(1, 3, figsize=(width, 5.1))
    fig.subplots_adjust(
        left=0.335 * PAGE / width,
        right=1 - 0.015 * PAGE / width,
        top=0.865,
        bottom=0.405,
        wspace=0.14,
    )
    ahead = behind = total = splits = 0
    for mark, ax, key in zip("abc", axes, keys, strict=True):
        name, directory, tasks, metric, budgets, _unit = BENCH[key]
        frame = load(directory, tasks, metric)
        higher, budget = metric == "auroc", budgets[-1]
        scored = set(frame["arm"].unique().to_list())
        reference, ref_half = raw(frame, [REFERENCE], budget)
        ax.axvspan(reference - ref_half, reference + ref_half, color="#F1F1F1", lw=0, zorder=1)
        ax.axvline(reference, color=INK, lw=1.6, ls=(0, (4, 2)), zorder=2)
        for y, (arms, _label, colour, marker) in enumerate(FINAL):
            have = [a for a in arms if a in scored]
            if not have:
                ax.text(
                    0.5,
                    y,
                    "not run",
                    transform=ax.get_yaxis_transform(),
                    fontsize=7,
                    color=MUTED,
                    style="italic",
                    ha="center",
                    va="center",
                )
                continue
            mean, half = raw(frame, have, budget)
            verdict = beats(frame, have, budget, higher)
            splits = max(splits, per_split(frame, have, budget).height)
            total, ahead, behind = total + 1, ahead + (verdict == 1), behind + (verdict == -1)
            ax.errorbar(mean, y, xerr=half, fmt="none", ecolor=colour, elinewidth=1.3, zorder=3)
            ax.plot(
                [mean],
                [y],
                marker=marker,
                ms=6.5,
                ls="none",
                mec=colour,
                mew=1.3,
                mfc=colour if verdict else "white",
                zorder=4,
            )
        # What always answering the average training value would score, for the error panels.
        floor = AVERAGE.get(tasks[0]) if not higher else None
        if floor is not None:
            low, high = ax.get_xlim()
            on_scale = floor < high + 0.6 * (high - low)
            if on_scale:
                ax.axvline(floor, color=RED, lw=1.4, ls=(0, (1, 1.6)), zorder=2)
                ax.set_xlim(low, max(high, floor + 0.06 * (high - low)))
            ax.text(
                0.5,
                -0.225,
                f"average guess: {floor:.2f} (dotted line)"
                if on_scale
                else f"average guess: {floor:.1f}, off scale →",
                transform=ax.transAxes,
                fontsize=7.4,
                color=RED,
                ha="center",
                va="top",
                fontweight="bold",
            )
        # After the guess line is placed, so the panel is exactly twice the range it
        # had before, and the line is on or off scale exactly as before.
        zoom_out(ax, 2.0, lower=0.0, upper=1.0 if higher else None)
        ax.set_ylim(len(FINAL) - 0.5, -0.5)
        ax.set_yticks(range(len(FINAL)))
        ax.set_yticklabels([f[1] for f in FINAL] if key == keys[0] else [], fontsize=8)
        if key == keys[0]:
            # 14 points left of the axis: flush with the tick labels (pad=14).
            ax.text(
                0,
                1.025,
                "CheMeleon pretrained on:",
                transform=ax.transAxes + ScaledTranslation(-14 / 72, 0, fig.dpi_scale_trans),
                fontsize=8,
                color=INK,
                ha="right",
                va="bottom",
            )
        ax.tick_params(axis="y", length=0, pad=14)
        ax.locator_params(axis="x", nbins=6)
        thin_grid(ax)
        ax.set_title(
            f"({mark}) {name.split(',')[0]}",
            loc="left",
            pad=17,
            color=INK,
            fontweight="bold",
            fontsize=8.8,
        )
        size = "all labels" if budget < 0 else f"{int(budget):,} labels"
        ax.set_xlabel(
            "AUROC   →  right is better" if higher else "←  left is better   RMSE",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            labelpad=5,
        )
        ax.text(
            0,
            1.025,
            f"{size} · {'AUROC' if higher else 'RMSE'}",
            transform=ax.transAxes,
            fontsize=7.4,
            color=MUTED,
            va="bottom",
        )
    # Centred over the three panels, not over the page: the row labels take the left third.
    centre = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(
        centre,
        0.99,
        "Pretrained models against Chemprop + descriptors, with the most labels",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        va="top",
        ha="center",
    )
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INK,
                lw=1.6,
                ls=(0, (4, 2)),
                label="Chemprop + descriptors (average)",
            ),
            Patch(
                facecolor="#F1F1F1",
                edgecolor="none",
                label="grey band: 95% interval of the dashed line",
            ),
            Line2D(
                [],
                [],
                color=RED,
                lw=1.4,
                ls=(0, (1, 1.6)),
                label="always predicting the average",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc=MUTED,
                lw=1.3,
                ms=6,
                label="a pretrained model, 95% interval",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc=MUTED,
                ls="none",
                ms=6,
                label="filled: reliably different from Chemprop + desc.",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc="white",
                mew=1.3,
                ls="none",
                ms=6,
                label="open: not reliably different from Chemprop + desc.",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(centre, 0.155),
        ncol=2,
        fontsize=7.8,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.3,
    )
    note(
        fig,
        f"One score per model: {ahead} of {total} are reliably better than Chemprop + "
        f"descriptors, {behind} reliably worse. The filled or open marker gives that verdict,\n"
        "so a bar that overlaps the grey band is not a tie. Averages are over the "
        f"{splits} train/test splits; an interval says where the average would land with\n"
        'other splits, and "reliably different" is tested split by split. Biological origin: '
        "5,000 labels, the largest budget run.\n"
        "PTP1B in potency units; vapour pressure in log10 mmHg, repaired splits. The released "
        "model's own pretraining set contains\n"
        "98% of the vapour-pressure molecules, 27% of PTP1B and 17% of biological origin.",
        y=0.012,
    )
    caption = (
        "Raw score of each pretrained model at the largest label budget, beside Chemprop given "
        "the 1,613 Mordred descriptors (dashed line, grey band its 95% interval). Each point is "
        f"the mean over the {splits} splits, models of one corpus averaged inside a split. A "
        "filled marker means the paired difference against Chemprop + descriptors has a 95% "
        f"interval excluding zero. {ahead} of {total} are reliably better, {behind} worse."
    )
    print(save(fig, "raw_final", caption=caption))


def main() -> None:
    use()
    final_figure()
    figure(
        "raw_corpora",
        ["origin", "ptp1b", "vpc"],
        CORPORA,
        "Four pretraining corpora against Chemprop + descriptors",
        "Four corpora of 25,000 molecules, three models each: ",
    )
    figure(
        "raw_volatile",
        ["vp", "vpc"],
        VOLATILE,
        "Volatile-selected corpora against Chemprop + descriptors, on vapour pressure",
        "The same models on two families of splits: ",
        " Pyrfume is one model; the others are three.",
    )
    figure(
        "raw_baselines",
        ["origin", "ptp1b", "vpc"],
        BASELINES,
        "Pretrained CheMeleon and the other baselines against Chemprop + descriptors",
        "",
        " The forest is fitted on the training labels alone.",
    )


if __name__ == "__main__":
    main()
