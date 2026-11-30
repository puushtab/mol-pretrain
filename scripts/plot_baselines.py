"""Did pretraining beat the baselines, and is the descriptor baseline a fair one?

    .venv/bin/python scripts/plot_baselines.py

The question the project was set up to answer, on one slide. One panel per
benchmark, the label budget along the bottom. Every line is general-PubChem
pretraining (three benchmark-free draws of 25,000 molecules) MINUS one
baseline, paired over the ten splits, so above zero means pretraining wins.

Four baselines:

    large network, no pretraining        what pretraining adds to the network
    large network + descriptors          THE CONTROL THAT WAS MISSING. The same
                                         8.7-million-parameter network, untrained,
                                         handed the 1,613 Mordred descriptors
                                         CheMeleon is pretrained to predict
    Chemprop + descriptors               the protocol's reference to beat, a
                                         network forty times smaller
    random forest, Morgan fingerprints   fitted on the same training labels

The team report of 28 November could not say whether losing to, or beating,
Chemprop + descriptors was about pretraining or about network size, because
the two differed in both. The second line settles it: where it tracks the
third, size is not what decides the comparison.

Vapour pressure is shown on the repaired splits.

The same comparison is drawn twice, because each form hides something.

    baselines        pretraining MINUS each baseline, paired on the split. This
                     is the test: the split-to-split variation, which every
                     model shares, cancels.
    baselines_raw    the raw score of every model, by label budget. This is
                     what a reader asks for first: how good is anything? Its
                     bars are the spread of a mean over ten splits, and since
                     the splits differ more than the models do they overlap
                     even where the paired difference is clear. The figure
                     says so, and names the paired one as the test.

The raw figure also carries plain Chemprop, and for the two regression tasks
what always predicting the mean training label would score, computed from the
frozen splits and cached in docs/results/per-run/mean-predictor.json.

Writes docs/figures/baselines.{pdf,png} and docs/figures/baselines_raw.{pdf,png}.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import BLUE, GREY, INK, MUTED, PAGE, note, save, title, use  # noqa: E402
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = [f"pubchem_noleak_n25000_s{i}" for i in range(3)]
# (panel title, unit line, run directory, tasks, metric, budgets)
PANELS = [
    (
        "Biological origin",
        "AUROC points",
        "finetune_a19",
        ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        "auroc",
        [100.0, 500.0, 1000.0, 5000.0],
    ),
    (
        "PTP1B inhibition",
        "RMSE, potency units",
        "finetune_bench",
        ["ptp1b"],
        "rmse",
        [50.0, 100.0, -1.0],
    ),
    (
        "Vapour pressure",
        "repaired splits · RMSE, log10 mmHg",
        "finetune_vp_clustered",
        ["vapor_pressure_clustered"],
        "rmse",
        [100.0, 500.0, 1000.0, -1.0],
    ),
]
# A baseline so far behind on one benchmark that drawing it would hide the rest.
OFF_SCALE = {"Vapour pressure": "forest_trainonly"}
# (arm, legend label, colour, marker, line style, line width)
BASELINES = [
    ("scratch", "large network, no pretraining", GREY, "o", (0, (1, 1.5)), 1.0),
    ("scratch_descriptors", "large network + descriptors (same size)", BLUE, "s", "-", 1.8),
    ("chemprop_descriptors", "Chemprop + descriptors (40x smaller)", INK, "D", (0, (4, 2)), 1.1),
    ("forest_trainonly", "random forest, same labels", GREY, "^", (0, (4, 1.5, 1, 1.5)), 1.0),
]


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


def paired(frame, arms, against, budget, sign) -> tuple[float, float, int]:
    joined = per_split(frame, arms, budget).join(
        per_split(frame, against, budget), on="seed", suffix="_b"
    )
    values = ((joined["v"] - joined["v_b"]) * sign).to_numpy()
    n = len(values)
    if n < 2:
        return float("nan"), float("nan"), n
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def gain_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.95))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.745, bottom=0.30, wspace=0.24)
    table, splits = [], 0
    for mark, ax, (name, unit, directory, tasks, metric, budgets) in zip(
        "abc", axes, PANELS, strict=True
    ):
        frame = load(directory, tasks, metric)
        sign = 100.0 if metric == "auroc" else -1.0
        xs = np.arange(len(budgets))
        offsets = np.linspace(-0.2, 0.2, len(BASELINES))
        for offset, (arm, label, colour, marker, style, width) in zip(
            offsets, BASELINES, strict=True
        ):
            stat = [paired(frame, PRETRAINED, [arm], budget, sign) for budget in budgets]
            means = np.array([s[0] for s in stat])
            halves = np.array([s[1] for s in stat])
            splits = max(splits, *(s[2] for s in stat))
            for budget, mean, half in zip(budgets, means, halves, strict=True):
                table.append((name, label, budget, mean, half))
            if arm == OFF_SCALE.get(name):
                # Drawn, it would set the axis and flatten the three lines that matter.
                ax.text(
                    0.97,
                    0.04,
                    f"random forest: pretraining ahead by\n{means.min():.1f} to {means.max():.1f}, "
                    "off this scale",
                    transform=ax.transAxes,
                    fontsize=7.2,
                    color=GREY,
                    va="bottom",
                    ha="right",
                    linespacing=1.35,
                )
                continue
            ax.plot(xs + offset, means, color=colour, ls=style, lw=width, zorder=3)
            ax.errorbar(
                xs + offset,
                means,
                yerr=halves,
                fmt=marker,
                color=colour,
                ms=4.4,
                lw=1.1,
                mec="white",
                mew=0.6,
                zorder=4,
            )
        ax.axhline(0, color=INK, lw=0.9, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(["all" if b < 0 else f"{int(b):,}" for b in budgets])
        ax.set_xlim(-0.5, len(budgets) - 0.5)
        ax.set_xlabel("labels used to fine-tune", fontsize=7.6, color=MUTED, labelpad=2)
        thin_grid(ax, axis="y")
        ax.set_title(
            f"({mark}) {name}", loc="left", pad=13, color=INK, fontweight="bold", fontsize=8.8
        )
        ax.text(0, 1.025, unit, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom")
    axes[0].set_ylabel("pretraining minus baseline", fontsize=7.8, color=MUTED, labelpad=3)

    title(
        fig,
        "Pretraining beats every baseline on biological origin from 500 labels, but not the "
        "descriptors on vapour pressure",
        "Each line is PubChem-pretrained CheMeleon minus one baseline, paired over the ten "
        "splits; above zero, pretraining is better.\nBlue is the control that was missing: "
        "the same large network, untrained, handed the descriptors. It tracks Chemprop + "
        "descriptors.",
        y=0.99,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=colour,
                marker=marker,
                ls=style,
                lw=width,
                ms=4.4,
                mec="white",
                label=label,
            )
            for _arm, label, colour, marker, style, width in BASELINES
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=2,
        fontsize=7.8,
        handlelength=2.8,
        columnspacing=2.2,
    )
    note(
        fig,
        f"Mean and 95% interval over the {splits} splits; three benchmark-free PubChem draws of "
        "25,000 molecules, averaged inside a split.\nDifferences in error are sign-flipped. "
        "The random forest is fitted on the training labels alone, the labels a network spends "
        "on its weights.",
        y=0.012,
    )
    caption = (
        "General-PubChem pretraining against four baselines. Each point is the mean over the "
        f"{splits} splits of the paired difference between CheMeleon pretrained on 25,000 "
        "benchmark-free PubChem molecules (three draws, averaged inside a split) and one "
        "baseline, oriented so that above zero pretraining is better; bars are 95% Student-t "
        "intervals. The baselines are the same 8.7-million-parameter network with no "
        "pretraining; that network, untrained, given the 1,613 Mordred descriptors CheMeleon is "
        "pretrained to predict; Chemprop, a network forty times smaller, given the same "
        "descriptors, which is the protocol's reference; and a random forest on Morgan "
        "fingerprints fitted on the same training labels. The large and the small network "
        "given descriptors track each other on all three benchmarks, so the comparison against "
        "Chemprop + descriptors is not a comparison of network sizes. Vapour pressure is on the "
        "repaired splits. For biological origin the three tasks are averaged inside a split."
    )
    print(save(fig, "baselines", caption=caption))
    for name, label, budget, mean, half in table:
        flag = "*" if abs(mean) > half else " "
        tag = "all" if budget < 0 else f"{int(budget)}"
        print(f"  {name:<18} vs {label:<40} {tag:>5}: {mean:+.3f} ± {half:.3f}{flag}")


# ------------------------------------------------------------------ raw scores
MEAN_CACHE = ROOT / "docs" / "results" / "per-run" / "mean-predictor.json"
LIGHT = "#9A9A9A"
# (arms, legend label, colour, marker, line style, line width)
RAW_SERIES = [
    (PRETRAINED, "CheMeleon pretrained on PubChem", BLUE, "o", "-", 2.0),
    (["scratch"], "same network, no pretraining", GREY, "o", (0, (1, 1.5)), 1.0),
    (["scratch_descriptors"], "same network + descriptors", INK, "s", "-", 0.9),
    (["chemprop_descriptors"], "Chemprop + descriptors", INK, "D", (0, (4, 2)), 0.9),
    (["chemprop"], "Chemprop", LIGHT, "v", "-", 0.9),
    (["forest_trainonly"], "random forest, same labels", GREY, "^", (0, (4, 1.5, 1, 1.5)), 0.9),
]


def mean_predictor(task: str) -> float | None:
    """RMSE of always predicting the mean training label, averaged over the splits.

    Read from the frozen splits and the task's own file, then cached, so that
    the figure can be redrawn without the shared filesystem.
    """
    cached = json.loads(MEAN_CACHE.read_text()) if MEAN_CACHE.exists() else {}
    if task in cached:
        return cached[task]
    import yaml

    data = Path(os.environ.get("NC_DATA_DIR", Path.home() / "orcd/scratch/natural-compounds-data"))
    config = yaml.safe_load((ROOT / "configs" / "tasks" / f"{task}.yaml").read_text())
    source = data / Path(config["source"]).relative_to("data")
    splits = data / "processed" / "splits" / task
    if not source.exists() or not splits.exists():
        return None
    target = pl.read_csv(source)[config["target_columns"][0]].to_numpy().astype(float)
    scores = []
    for seed in config["seeds"]:
        split = json.loads((splits / f"seed{seed}.json").read_text())
        guess = np.nanmean(target[split["train"]])
        scores.append(float(np.sqrt(np.nanmean((target[split["test"]] - guess) ** 2))))
    cached[task] = float(np.mean(scores))
    MEAN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    MEAN_CACHE.write_text(json.dumps(dict(sorted(cached.items())), indent=2) + "\n")
    return cached[task]


def raw(frame: pl.DataFrame, arms: list[str], budget: float) -> tuple[float, float, int]:
    """Mean raw score over the splits, and the 95% half-width of that mean."""
    values = per_split(frame, arms, budget)["v"].to_numpy()
    n = len(values)
    if n < 2:
        return float("nan"), float("nan"), n
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def budget_name(budget: float) -> str:
    return "all labels" if budget < 0 else f"{int(budget):,} labels"


def where_best(best: list[float], budgets: list[float]) -> str:
    """'from 500 labels', 'at every budget', 'at no budget', or a plain list."""
    if not best:
        return "at no budget"
    if len(best) == len(budgets):
        return "at every budget"
    if best == budgets[-len(best) :]:
        return f"from {budget_name(best[0])}"
    names = [budget_name(b).removesuffix(" labels") for b in best]
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"at {joined} labels"


def short(name: str) -> str:
    """A panel's name as it reads inside a sentence."""
    return {"PTP1B inhibition": "PTP1B"}.get(name, name.lower())


def raw_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 4.7))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.795, bottom=0.335, wspace=0.25)
    splits, leads, mean_lines, mean_drawn = 0, [], [], False
    for mark, ax, (name, _unit, directory, tasks, metric, budgets) in zip(
        "abc", axes, PANELS, strict=True
    ):
        frame = load(directory, tasks, metric)
        higher = metric == "auroc"
        xs = np.arange(len(budgets))
        offsets = np.linspace(-0.26, 0.26, len(RAW_SERIES))
        means_by_series = {}
        for offset, (arms, label, colour, marker, style, width) in zip(
            offsets, RAW_SERIES, strict=True
        ):
            stat = [raw(frame, arms, budget) for budget in budgets]
            means = np.array([s[0] for s in stat])
            halves = np.array([s[1] for s in stat])
            splits = max(splits, *(s[2] for s in stat))
            means_by_series[label] = means
            if arms == [OFF_SCALE.get(name)]:
                ax.text(
                    0.97,
                    0.97,
                    f"random forest: {means.min():.1f} to {means.max():.1f},\noff this scale",
                    transform=ax.transAxes,
                    fontsize=7.2,
                    color=GREY,
                    va="top",
                    ha="right",
                    linespacing=1.35,
                )
                continue
            lead = arms == PRETRAINED
            ax.plot(xs + offset, means, color=colour, ls=style, lw=width, zorder=5 if lead else 3)
            ax.errorbar(
                xs + offset,
                means,
                yerr=halves,
                fmt=marker,
                color=colour,
                ms=4.8 if lead else 3.8,
                lw=1.1 if lead else 0.8,
                mec="white",
                mew=0.6,
                zorder=6 if lead else 4,
            )
        # Where the pretrained model has the best mean, counted over every series drawn or not.
        table = np.vstack(list(means_by_series.values()))
        winner = table.argmax(axis=0) if higher else table.argmin(axis=0)
        leads.append(
            (name, where_best([b for b, w in zip(budgets, winner, strict=True) if w == 0], budgets))
        )
        if not higher:
            floor = mean_predictor(tasks[0])
            if floor is not None:
                low, high = ax.get_ylim()
                if floor < high + 0.25 * (high - low):
                    ax.axhline(floor, color=LIGHT, lw=0.9, ls=(0, (1, 2)), zorder=2)
                    mean_drawn = True
                else:
                    mean_lines.append(f"{name.lower()} {floor:.1f}")
        ax.set_xticks(xs)
        ax.set_xticklabels(["all" if b < 0 else f"{int(b):,}" for b in budgets])
        ax.set_xlim(-0.55, len(budgets) - 0.45)
        ax.set_xlabel("labels used to fine-tune", fontsize=7.6, color=MUTED, labelpad=2)
        thin_grid(ax, axis="y")
        ax.set_title(
            f"({mark}) {name}", loc="left", pad=13, color=INK, fontweight="bold", fontsize=8.8
        )
        unit = "AUROC · higher is better" if higher else "RMSE · lower is better"
        ax.text(0, 1.025, unit, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom")

    title(
        fig,
        "Raw scores: pretrained CheMeleon and every baseline, by label budget",
        "Pretrained has the best mean "
        + "; ".join(f"{place} on {short(name)}" for name, place in leads)
        + ".\nBars are the spread over splits, which every model shares, so overlapping bars are "
        "not a tie: the paired figure is the test.",
        y=0.99,
    )
    handles = [
        Line2D([], [], color=c, marker=m, ls=ls, lw=w, ms=4.4, mec="white", label=label)
        for _arms, label, c, m, ls, w in RAW_SERIES
    ]
    if mean_drawn:
        handles.append(
            Line2D([], [], color=LIGHT, lw=0.9, ls=(0, (1, 2)), label="always predicting the mean")
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        fontsize=7.8,
        handlelength=2.8,
        columnspacing=2.0,
    )
    extra = (
        f" Always predicting the mean scores {', '.join(mean_lines)}, off the scale."
        if mean_lines
        else ""
    )
    note(
        fig,
        f"Mean over the {splits} splits with a 95% interval of that mean; PubChem pretraining is "
        "three benchmark-free draws of 25,000 molecules.\n"
        "PTP1B in potency units; vapour pressure in log10 mmHg, on the repaired splits." + extra,
        y=0.012,
    )
    caption = (
        "Raw scores of pretrained CheMeleon and of every baseline, by number of labels used for "
        f"fine-tuning. Each point is the mean over the {splits} splits and each bar the 95% "
        "Student-t interval of that mean. The models are CheMeleon pretrained on 25,000 "
        "benchmark-free PubChem molecules (three draws, averaged inside a split); the same "
        "8.7-million-parameter network with no pretraining; that network, untrained, given the "
        "1,613 Mordred descriptors; Chemprop, forty times smaller, with and without the same "
        "descriptors; and a random forest on Morgan fingerprints fitted on the same training "
        "labels. Biological origin is the mean AUROC of its three tasks; PTP1B and vapour "
        "pressure are RMSE, the latter on the repaired splits. The pretrained model has the "
        "best mean score "
        + "; ".join(f"{place} on {short(name)}" for name, place in leads)
        + ". The bars measure how much a mean moves from split to split, and every model is "
        "scored on the same splits, so two overlapping bars are not evidence of a tie: the "
        "paired differences, in which that shared variation cancels, are in the companion "
        "figure (baselines)."
    )
    print(save(fig, "baselines_raw", caption=caption))
    for name, place in leads:
        print(f"  pretrained has the best mean {place} on {name}")


def main() -> None:
    use()
    gain_figure()
    # raw_figure() drew the untrained network as a series. Superseded by
    # scripts/plot_raw_scores.py (raw_baselines), which compares against
    # Chemprop + descriptors only.


if __name__ == "__main__":
    main()
