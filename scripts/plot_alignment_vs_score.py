"""Does a corpus that looks more like the benchmark predict it better?

    .venv/bin/python scripts/plot_alignment_vs_score.py

Horizontal axis: how far a pretraining corpus sits from the vapour-pressure
benchmark, as the mean absolute gap between their molecular-weight percentiles
(10/25/50/75/90). Vertical axis: what that corpus scored on vapour pressure
against a general PubChem corpus of the same size, with all labels, paired over
the ten REPAIRED splits, with the sign flipped so that up is better.

THE FIRST VERSION OF THIS FIGURE WAS ON THE FROZEN SPLITS AND SAID THE OPPOSITE.
There the correlation was nil (r = +0.01), and the figure was titled "corpora
that look more like the benchmark do not predict it better". That reading
leaned on one model with an interval of +/- 0.28, on splits that never test the
benchmark's ring-free half. On the repaired splits, with every model scored on
30 November, the intervals are two to three times tighter and the picture has
two halves: no corpus closer to the benchmark than general PubChem beats it,
and the corpora further away are worse. So the title is no longer typed. It is
chosen from the intervals at run time.

Distance and source are confounded and the figure cannot separate them: the
corpora further away than general PubChem are also drawn from other libraries
(ZINC, COCONUT). The caption says so.

The control is the best available at each size: at 25,000 molecules a general
PubChem draw with the benchmark molecules removed, matching how the arms
themselves were built, and at 10,000 and 50,000, where no such draw was
pretrained, the plain general draws.

A corpus with three pretrained models is placed at the distance of its first
draw; the draws come from one pool by one rule. Molecular weights are parsed
once and cached in docs/results/per-run, because re-reading the corpora from
the shared filesystem to redraw a figure is rude.

Writes docs/figures/alignment_vs_score.{pdf,png}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from matplotlib import pyplot as plt
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402  # noqa: E402
    BAND,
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
)
from _figstyle import grid as thin_grid  # noqa: E402

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/gdupuis/orcd/scratch/natural-compounds-data")
CORPORA = DATA / "processed" / "corpora"
CACHE = ROOT / "docs" / "results" / "per-run" / "corpus-weight-distance.json"

QUANTILES = [10, 25, 50, 75, 90]
PUBCHEM_10K = ["pubchem_n10000_s0", "pubchem_n10000_s1"]
PUBCHEM_25K = [f"pubchem_noleak_n25000_s{i}" for i in range(3)]
PUBCHEM_50K = ["pubchem_n50000_s0", "pubchem_n50000_s1"]
# (label, the drawn corpora, the general-PubChem models of the same size, colour, marker)
ARMS = [
    ("Pyrfume odorants, 8,319", ["pyrfume_noleakskel_n8319_s0"], PUBCHEM_10K, PURPLE, "D"),
    (
        "PubChem volatile-like, 10,000",
        ["pubchem_volatilelike_noleakskel_n10000_s0"],
        PUBCHEM_10K,
        PURPLE,
        "o",
    ),
    (
        "PubChem volatile-like, 25,000",
        [f"pubchem_volatilelike_noleakskel_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        PURPLE,
        "s",
    ),
    (
        "PubChem volatile-like, 50,000",
        ["pubchem_volatilelike_noleakskel_n50000_s0"],
        PUBCHEM_50K,
        PURPLE,
        "X",
    ),
    (
        "PubChem lowest boiling point, 25,000",
        [f"pubchem_joback_noleakskel_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        PURPLE,
        "h",
    ),
    (
        "ZINC natural-product-like, 25,000",
        [f"zinc_nplike_noleak_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        GREEN,
        "^",
    ),
    (
        "ZINC general, 25,000",
        [f"zinc_general_noleak_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        GREEN,
        "v",
    ),
    (
        "COCONUT natural products, 25,000",
        [f"coconut_noleakskel_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        VERMILLION,
        "P",
    ),
]


def weights(smiles: list[str], cap: int = 25000) -> np.ndarray:
    out = []
    for text in smiles[:cap]:
        mol = Chem.MolFromSmiles(str(text))
        if mol is not None:
            out.append(Descriptors.MolWt(mol))
    return np.array(out)


def benchmark_percentiles() -> np.ndarray:
    config = yaml.safe_load((ROOT / "configs" / "tasks" / "vapor_pressure.yaml").read_text())
    path = DATA / Path(config["source"]).relative_to("data")
    frame = pl.read_csv(path)
    return np.percentile(weights(frame[config["smiles_column"]].to_list(), cap=10**6), QUANTILES)


def distances(runs: list[str]) -> dict[str, float]:
    """Mean absolute gap to the benchmark's weight percentiles, cached on disk."""
    cached = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    missing = [r for r in runs if r not in cached]
    if missing:
        reference = benchmark_percentiles()
        for run in missing:
            path = CORPORA / f"{run}.csv"
            if not path.exists():
                raise SystemExit(f"{path} is missing; prepare that corpus first")
            frame = pl.read_csv(path)
            gaps = np.percentile(weights(frame["smiles"].to_list()), QUANTILES) - reference
            cached[run] = float(np.abs(gaps).mean())
            print(f"  measured {run}: {cached[run]:.1f} g/mol", flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(dict(sorted(cached.items())), indent=2) + "\n")
    return cached


def per_split(frame: pl.DataFrame, arms: list[str]) -> pl.DataFrame:
    return (
        frame.filter(
            pl.col("arm").is_in(arms)
            & (pl.col("task") == "vapor_pressure_clustered")
            & (pl.col("budget") == -1.0)
        )
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def contrast(frame, arms_a, arms_b) -> tuple[float, float, int]:
    joined = per_split(frame, arms_a).join(per_split(frame, arms_b), on="seed", suffix="_b")
    values = ((joined["v"] - joined["v_b"]) * -1.0).to_numpy()
    n = len(values)
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def main() -> None:
    use()
    path = ROOT / "runs" / "finetune_vp_clustered" / "results_per_run.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; score that directory with scripts/evaluate.py first")
    scores = pl.read_csv(path, infer_schema_length=100000).with_columns(
        pl.col("label_count").cast(pl.Float64).fill_null(-1.0).alias("budget")
    )

    wanted = [runs[0] for _l, runs, _p, _c, _m in ARMS] + ["pubchem_n25000_s0"]
    gap = distances(wanted)
    points, splits = [], 0
    for label, runs, pubchem, colour, marker in ARMS:
        mean, half, splits = contrast(scores, runs, pubchem)
        points.append((label, gap[runs[0]], mean, half, colour, marker))
    pubchem_gap = gap["pubchem_n25000_s0"]
    _, floor, _ = contrast(scores, PUBCHEM_25K[:1], PUBCHEM_25K[1:2])

    x = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])
    r_arms, p_arms = stats.pearsonr(x, y)
    r_all, p_all = stats.pearsonr(np.append(x, pubchem_gap), np.append(y, 0.0))
    rho, p_rho = stats.spearmanr(x, y)
    closer = [p for p in points if p[1] < pubchem_gap]
    further = [p for p in points if p[1] > pubchem_gap]
    closer_better = [p for p in closer if p[2] - p[3] > 0]
    closer_worse = [p for p in closer if p[2] + p[3] < 0]
    further_worse = [p for p in further if p[2] + p[3] < 0]

    fig, ax = plt.subplots(figsize=(PAGE, 3.7))
    fig.subplots_adjust(left=0.118, right=0.635, top=0.74, bottom=0.25)
    ax.axhspan(-abs(floor), abs(floor), color=BAND, lw=0, zorder=1)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.axvline(pubchem_gap, color=INK, lw=0.6, ls=(0, (1, 2)), zorder=2)
    for label, dist, mean, half, colour, marker in points:
        ax.errorbar(
            dist,
            mean,
            yerr=half,
            fmt=marker,
            color=colour,
            ms=5,
            lw=1.3,
            mec="white",
            mew=0.6,
            zorder=3,
            label=label,
        )
    ax.scatter(
        [pubchem_gap],
        [0],
        s=52,
        marker="*",
        color=INK,
        zorder=4,
        label="general PubChem (the reference)",
    )
    ax.set_xlabel(
        "distance from the benchmark  →\nmean gap between molecular-weight percentiles, g/mol",
        fontsize=8,
        color=MUTED,
        labelpad=2,
    )
    ax.set_ylabel(
        "better on vapour pressure  →\ndifference in RMSE against general PubChem",
        fontsize=8,
        color=MUTED,
        labelpad=3,
    )
    thin_grid(ax, axis="both")
    ax.set_xlim(-10, 310)
    ax.margins(y=0.1)
    handles, labels = ax.get_legend_handles_labels()
    order = [*range(1, len(handles)), 0]  # the reference reads last, after the arms
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        bbox_to_anchor=(1.03, 1.03),
        fontsize=7.5,
        handletextpad=0.4,
        labelspacing=0.72,
        borderpad=0,
    )

    # The title is chosen from the intervals, never typed in advance.
    if not closer_better and further and len(further_worse) == len(further):
        headline = (
            "No corpus closer to the benchmark than general PubChem beats it; "
            "those further away are worse"
        )
    elif not closer_better and not further_worse:
        headline = "No corpus is distinguishable from general PubChem, near the benchmark or far"
    elif closer_better:
        headline = (
            f"{len(closer_better)} of {len(closer)} corpora closer to the benchmark beat "
            "general PubChem"
        )
    else:
        headline = (
            f"No closer corpus beats general PubChem; {len(further_worse)} of {len(further)} "
            "further away are worse"
        )
    title(
        fig,
        headline,
        f"{len(points)} corpora on the repaired splits, all labels: r = {r_arms:+.2f} "
        f"(p = {p_arms:.2f}); with general PubChem added, r = {r_all:+.2f} (p = {p_all:.2f}).\n"
        f"Closer than general PubChem: {len(closer)} corpora, {len(closer_better)} better, "
        f"{len(closer_worse)} worse. Further away: {len(further)}, {len(further_worse)} worse, "
        "and both are other libraries.",
        y=0.985,
    )
    note(
        fig,
        f"95% Student-t intervals over the {splits} repaired splits. Grey band: two general "
        "PubChem draws against each other. Dotted line: where general PubChem sits.\n"
        "Distance and source library are confounded: the corpora right of the dotted line are "
        "ZINC and COCONUT, so this cannot say which of the two costs them.",
        y=0.012,
    )
    caption = (
        "Distance of a pretraining corpus from the vapour-pressure benchmark against what it "
        "scored there. The horizontal axis is the mean absolute gap between the corpus and the "
        "benchmark at the 10th, 25th, 50th, 75th and 90th molecular-weight percentiles. The "
        "vertical axis is that corpus minus a general PubChem corpus of the same size, with all "
        f"labels, paired over the {splits} repaired splits, with the sign of the error flipped "
        "so that up is better; bars are 95% Student-t intervals over splits and the grey band "
        "is the same interval between two general PubChem draws. General PubChem sits at "
        f"{pubchem_gap:.0f} g/mol (dotted line), at zero by construction. Of the {len(closer)} "
        f"corpora closer to the benchmark, {len(closer_better)} is better than general PubChem "
        f"and {len(closer_worse)} worse; of the {len(further)} further away, "
        f"{len(further_worse)} are worse. Across the {len(points)} corpora r = {r_arms:+.2f} "
        f"(p = {p_arms:.2f}; Spearman {rho:+.2f}, p = {p_rho:.2f}), and r = {r_all:+.2f} "
        f"(p = {p_all:.2f}) with general PubChem added. Two cautions. The corpora further away "
        "are drawn from other libraries, ZINC and COCONUT, so distance and source are "
        "confounded and the trend may be either. And the same figure on the frozen scaffold "
        "splits, which never test a ring-free molecule, shows no trend at all (r = +0.01 on "
        "the models available on 29 November): the trend appears only once the benchmark "
        "tests its volatile half. At 25,000 molecules the reference is a general draw with the "
        "benchmark molecules removed; at 10,000 and 50,000 the plain general draws are used."
    )
    print(save(fig, "alignment_vs_score", caption=caption))
    print(
        f"  {len(points)} corpora: r={r_arms:+.3f} p={p_arms:.3f} | spearman {rho:+.3f} "
        f"p={p_rho:.3f} | with PubChem: r={r_all:+.3f} p={p_all:.3f}"
    )
    for label, dist, mean, half, _c, _m in points:
        flag = "*" if abs(mean) > half else " "
        print(f"  {label:<38} {dist:6.1f} g/mol   {mean:+.3f} ± {half:.3f}{flag}")


if __name__ == "__main__":
    main()
