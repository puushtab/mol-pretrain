"""Where the noise in each benchmark comes from, against what we try to detect.

    .venv/bin/python scripts/plot_noise_budget.py            # reuse the cached bootstrap
    .venv/bin/python scripts/plot_noise_budget.py --refresh  # recompute it

A score in this project is one number per split, and four things move it that
have nothing to do with the question being asked. This script measures each of
them in the benchmark's own units, at every label budget, and draws them beside
the two effects the project is about, so that "is this benchmark able to see
that effect?" can be read off a panel.

The sources, each a standard deviation of ONE score:

    test molecules    the same model scored on a bootstrap resample of its own
                      test fold. What a split's score would do if the fold had
                      happened to hold other molecules of the same kind.
    training seed     the same checkpoint fine-tuned on the same split with
                      three training seeds (runs/finetune_seeds). Drawn once
                      that directory has been scored.
    pretraining draw  three models pretrained on three draws of one corpus,
                      fine-tuned on the same split.
    split             the ten splits, raw: how much a score depends on which
                      scaffolds were held out.
    split, paired     the ten splits AFTER subtracting the untrained network on
                      the same split. Every comparison in the project is paired
                      this way, so this, not the raw one, is the split noise a
                      contrast actually carries.

And the two effects, as means over the ten splits:

    pretraining       general PubChem, 25,000 molecules, minus no pretraining
    corpus            the absolute difference between COCONUT and that PubChem

A mean over ten splits is resolved to about 0.7 of the paired split standard
deviation (Student-t, 95 per cent), which is the line an effect has to clear.

Writes docs/figures/noise_budget.{pdf,png} and
docs/results/per-run/noise-budget.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import BLUE, GREY, INK, MUTED, PAGE, VERMILLION, note, save, title, use  # noqa: E402
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "results" / "per-run" / "noise-budget.csv"
SEEDS = ROOT / "runs" / "finetune_seeds"

PRETRAINED = [f"pubchem_noleak_n25000_s{i}" for i in range(3)]
COCONUT = [f"coconut_noleakskel_n25000_s{i}" for i in range(3)]
# (key, panel title, run directory, tasks, metric, budgets, unit, scale)
BENCHMARKS = [
    (
        "origin",
        "Biological origin",
        "finetune_a19",
        ["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        "auroc",
        [100.0, 500.0, 1000.0, 5000.0],
        "AUROC points",
        100.0,
    ),
    (
        "ptp1b",
        "PTP1B inhibition",
        "finetune_bench",
        ["ptp1b"],
        "rmse",
        [50.0, 100.0, -1.0],
        "RMSE, potency units",
        1.0,
    ),
    (
        "vp",
        "Vapour pressure",
        "finetune_bench",
        ["vapor_pressure"],
        "rmse",
        [100.0, 500.0, 1000.0, -1.0],
        "frozen splits · RMSE",
        1.0,
    ),
    (
        "vpc",
        "Vapour pressure",
        "finetune_vp_clustered",
        ["vapor_pressure_clustered"],
        "rmse",
        [100.0, 500.0, 1000.0, -1.0],
        "repaired splits · RMSE",
        1.0,
    ),
]
# (column in the table, legend label, colour, marker, line style, is an effect)
SERIES = [
    ("effect_pretraining", "effect: pretraining", BLUE, "o", "-", True),
    ("effect_corpus", "effect: COCONUT vs PubChem", VERMILLION, "D", "-", True),
    ("sd_split", "noise: split, raw", GREY, "^", (0, (1, 1.5)), False),
    ("sd_split_paired", "noise: split, paired", GREY, "v", "-", False),
    ("sd_draw", "noise: pretraining draw", GREY, "s", (0, (4, 2)), False),
    ("sd_test", "noise: test molecules", GREY, "x", (0, (4, 1.5, 1, 1.5)), False),
    ("sd_seed", "noise: training seed", GREY, "P", (0, (2, 1)), False),
]
BOOTSTRAPS = 200


def load(directory: Path, metric: str) -> pl.DataFrame:
    path = directory / "results_per_run.csv"
    frame = pl.read_csv(path, infer_schema_length=100000)
    return frame.filter(pl.col("metric") == metric).with_columns(
        pl.col("label_count").cast(pl.Float64).fill_null(-1.0).alias("budget")
    )


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    positives = y > 0.5
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_sd(directory: Path, arm: str, task: str, seed: int, budget: float, metric: str):
    """Standard deviation of one cell's score under resampling of its test fold."""
    label = "all" if budget < 0 else str(int(budget))
    path = directory / f"{arm}__{task}__split{seed}__n{label}" / "predictions.csv"
    if not path.exists():
        return None
    cell = pl.read_csv(path)
    y = cell["y_true"].to_numpy()
    # AUROC is scored on the logit: a float32 probability ties at exactly 1.0.
    score = cell["y_logit" if "y_logit" in cell.columns else "y_pred"].to_numpy()
    rng = np.random.default_rng(1000 * seed + int(abs(budget)))
    values = []
    for _ in range(BOOTSTRAPS):
        pick = rng.integers(0, len(y), len(y))
        if metric == "auroc":
            values.append(auroc(y[pick], score[pick]))
        else:
            values.append(float(np.sqrt(np.mean((y[pick] - score[pick]) ** 2))))
    return float(np.nanstd(values, ddof=1))


def rms(values) -> float:
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return float(np.sqrt(np.mean(values**2))) if len(values) else float("nan")


def measure() -> pl.DataFrame:
    rows = []
    for key, _name, directory, tasks, metric, budgets, _unit, scale in BENCHMARKS:
        runs = ROOT / "runs" / directory
        frame = load(runs, metric)
        seeds_frame = load(SEEDS, metric) if (SEEDS / "results_per_run.csv").exists() else None
        sign = scale if metric == "auroc" else -scale
        for budget in budgets:
            block = frame.filter(pl.col("budget") == budget)
            per_task = {name: [] for name in ("split", "paired", "draw", "test", "seed")}
            gains, corpus = [], []
            for task in tasks:
                cells = block.filter(pl.col("task") == task)

                def by_split(arms, cells=cells):
                    return (
                        cells.filter(pl.col("arm").is_in(arms))
                        .group_by("seed")
                        .agg(pl.col("value").mean().alias("v"), pl.col("value").std().alias("sd"))
                        .sort("seed")
                    )

                pre, scratch, coconut = (
                    by_split(PRETRAINED),
                    by_split(["scratch"]),
                    by_split(COCONUT),
                )
                joined = pre.join(scratch, on="seed", suffix="_s").join(
                    coconut, on="seed", suffix="_c"
                )
                per_task["split"].append(float(pre["v"].std()) * scale)
                per_task["paired"].append(float((joined["v"] - joined["v_s"]).std()) * scale)
                per_task["draw"].append(rms(pre["sd"].to_list()) * scale)
                per_task["test"].append(
                    rms(
                        [
                            bootstrap_sd(runs, PRETRAINED[0], task, seed, budget, metric)
                            for seed in pre["seed"].to_list()
                        ]
                    )
                    * scale
                )
                gains.append(float((joined["v"] - joined["v_s"]).mean()) * sign)
                corpus.append(float((joined["v_c"] - joined["v"]).mean()) * sign)
                if seeds_frame is not None:
                    repeats = (
                        seeds_frame.filter(
                            (pl.col("task") == task)
                            & (pl.col("budget") == budget)
                            & (pl.col("arm") == PRETRAINED[0])
                        )
                        .group_by("seed")
                        .agg(pl.col("value").std().alias("sd"), pl.len().alias("n"))
                        .filter(pl.col("n") >= 2)
                    )
                    if repeats.height:
                        per_task["seed"].append(rms(repeats["sd"].to_list()) * scale)
            rows.append(
                {
                    "benchmark": key,
                    "budget": budget,
                    "sd_split": float(np.mean(per_task["split"])),
                    "sd_split_paired": float(np.mean(per_task["paired"])),
                    "sd_draw": float(np.mean(per_task["draw"])),
                    "sd_test": float(np.mean(per_task["test"])),
                    "sd_seed": float(np.mean(per_task["seed"])) if per_task["seed"] else None,
                    # Tasks that share splits are averaged before the sign is dropped.
                    "effect_pretraining": float(np.mean(gains)),
                    "effect_corpus": float(np.mean(corpus)),
                }
            )
            print(f"  measured {key} at {budget:g}", flush=True)
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="recompute the table")
    args = parser.parse_args()
    if args.refresh or not TABLE.exists():
        table = measure()
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        table.write_csv(TABLE)
    table = pl.read_csv(TABLE)

    use()
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 3.95))
    fig.subplots_adjust(left=0.055, right=0.992, top=0.74, bottom=0.335, wspace=0.27)
    have_seed = table["sd_seed"].is_not_null().any()
    for mark, ax, (key, name, _d, _t, _m, _budgets, unit, _s) in zip(
        "abcd", axes, BENCHMARKS, strict=True
    ):
        block = table.filter(pl.col("benchmark") == key).sort(
            pl.when(pl.col("budget") < 0).then(1e12).otherwise(pl.col("budget"))
        )
        xs = np.arange(block.height)
        for column, _label, colour, marker, style, effect in SERIES:
            values = np.abs(np.asarray(block[column].to_list(), dtype=float))
            if np.all(np.isnan(values)):
                continue
            ax.plot(
                xs,
                values,
                color=colour,
                marker=marker,
                ls=style,
                lw=1.6 if effect else 0.9,
                ms=4.6 if effect else 3.6,
                mec="white" if marker not in ("x",) else colour,
                mew=0.6 if marker != "x" else 0.9,
                zorder=4 if effect else 3,
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(xs)
        ax.set_xticklabels(["all" if b < 0 else f"{int(b):,}" for b in block["budget"].to_list()])
        ax.set_xlim(-0.35, block.height - 0.65)
        ax.set_xlabel("labels used to fine-tune", fontsize=7.6, color=MUTED, labelpad=2)
        thin_grid(ax, axis="y")
        ax.set_title(
            f"({mark}) {name}", loc="left", pad=13, color=INK, fontweight="bold", fontsize=8.6
        )
        ax.text(0, 1.025, unit, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom")

    title(
        fig,
        "What moves a score besides the question: the sources of noise against two effects",
        "Each grey line is the standard deviation of one score from one source; each coloured "
        "line is an effect, as a mean over the ten splits.\nAn effect is resolved when it sits "
        "above about 0.7 of the paired split noise. Vertical axes are logarithmic.",
        y=0.99,
    )
    handles = [
        Line2D(
            [],
            [],
            color=colour,
            marker=marker,
            ls=style,
            lw=1.6 if effect else 0.9,
            ms=4.6 if effect else 3.6,
            mec="white" if marker != "x" else colour,
            label=label,
        )
        for column, label, colour, marker, style, effect in SERIES
        if column != "sd_seed" or have_seed
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.085),
        ncol=4,
        fontsize=7.6,
        handlelength=2.6,
        columnspacing=1.8,
    )
    note(
        fig,
        "Measured on general PubChem, 25,000 molecules, benchmark-free, three draws; vapour "
        "pressure in log10 mmHg. The corpus effect is an absolute value."
        + (
            "\nTraining-seed noise: three seeds per split on one checkpoint; for biological "
            "origin it is measured on the plant task alone."
            if have_seed
            else "\nTraining-seed noise is being measured and is added when scored."
        ),
        y=0.012,
    )
    caption = (
        "Sources of noise in each benchmark, in the benchmark's own units, beside the two "
        "effects the project asks about. Grey lines are standard deviations of a single score: "
        "under bootstrap resampling of the test fold (test molecules), across three models "
        "pretrained on three draws of one corpus and fine-tuned on the same split (pretraining "
        "draw), across the ten splits (split, raw), and across the ten splits after subtracting "
        "the untrained network on the same split (split, paired)"
        + (
            ", and across three training seeds on the same split and checkpoint (training seed; "
            "for biological origin, the plant task alone)"
            if have_seed
            else ""
        )
        + ". Coloured lines are means over the ten splits: the gain of general PubChem "
        "pretraining over no pretraining, and the absolute difference between COCONUT and "
        "PubChem pretraining. Every comparison in the project is paired on the split, so the "
        "paired line is the split noise a contrast carries; a mean over ten splits is resolved "
        "to about 0.7 of it at 95%. For biological origin the three tasks are measured "
        "separately and averaged. Vertical axes are logarithmic."
    )
    print(save(fig, "noise_budget", caption=caption))
    with pl.Config(tbl_rows=20, tbl_cols=10, float_precision=3):
        print(table)


if __name__ == "__main__":
    main()
