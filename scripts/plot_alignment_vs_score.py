"""Does a corpus that looks more like the benchmark predict it better?

    .venv/bin/python scripts/plot_alignment_vs_score.py

Horizontal axis: how far a pretraining corpus sits from the vapour-pressure
benchmark, as the mean absolute gap between their molecular-weight percentiles
(10/25/50/75/90). Vertical axis: what that corpus scored on vapour pressure
against a general PubChem corpus of the same size, paired over the ten frozen
splits, with the sign flipped so that up is better.

If matching the benchmark's chemistry were what pretraining needs, the points
would fall from left to right and the leftmost would sit above zero. They do
neither. But seven corpora is seven points, and the caption says plainly what
that can and cannot rule out: a null here is weak evidence of no relationship,
not evidence of a strong one's absence.

The control is the best available at each size: at 25,000 molecules a general
PubChem draw with the benchmark molecules removed, matching how the arms
themselves were built, and at 10,000 and 50,000, where no such draw was
pretrained, the plain general draws. Choosing one or the other at 25,000 moves
every point by at most 0.012, which is far inside the intervals drawn.

Molecular weights are parsed once and cached in docs/results/per-run, because
re-reading seven corpora from the shared filesystem to redraw a figure is rude.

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
        ["pubchem_volatilelike_noleakskel_n25000_s0"],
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
            & (pl.col("task") == "vapor_pressure")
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
    scores = pl.read_csv(
        ROOT / "runs" / "finetune_bench" / "results_per_run.csv", infer_schema_length=100000
    ).with_columns(pl.col("label_count").fill_null(-1.0).alias("budget"))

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

    fig, ax = plt.subplots(figsize=(PAGE, 3.3))
    fig.subplots_adjust(left=0.118, right=0.655, top=0.76, bottom=0.265)
    ax.axhspan(-abs(floor), abs(floor), color=BAND, lw=0, zorder=1)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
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
        "distance from the benchmark  →\n" "mean gap between molecular-weight percentiles, g/mol",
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
    ax.margins(y=0.08)
    handles, labels = ax.get_legend_handles_labels()
    order = [*range(1, len(handles)), 0]  # the reference reads last, after the arms
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        bbox_to_anchor=(1.03, 1.03),
        fontsize=7.6,
        handletextpad=0.4,
        labelspacing=0.72,
        borderpad=0,
    )

    title(
        fig,
        "Corpora that look more like the benchmark do not predict it better",
        f"Seven corpora: r = {r_arms:+.2f} (p = {p_arms:.2f}); with general PubChem added, "
        f"r = {r_all:+.2f} (p = {p_all:.2f}).\nGeneral PubChem is the furthest corpus from the "
        "benchmark and no specialised corpus improves on it.",
        y=0.985,
    )
    note(
        fig,
        f"95% Student-t intervals over the {splits} frozen scaffold splits. Grey band: two "
        "general PubChem draws against each other.\n"
        "With seven corpora the correlation has little power, so this figure shows no "
        "relationship rather than establishing that none exists.",
        y=0.012,
    )
    caption = (
        "Aligning a pretraining corpus to the benchmark's chemistry did not improve prediction "
        "of vapour pressure. The horizontal axis is how far a corpus sits from the benchmark, "
        "measured as the mean absolute gap between their 10th, 25th, 50th, 75th and 90th "
        "molecular-weight percentiles; the corpora span an eight-fold range on it, from 33 to "
        "283 g/mol. The vertical axis is that corpus minus a general PubChem corpus of the same "
        f"size on vapour pressure, paired over the {splits} frozen Murcko-scaffold splits, with "
        "the sign of the error flipped so that up is better; bars are 95% Student-t intervals "
        "over splits and the grey band is the same interval between two general PubChem draws. "
        "At 25,000 molecules the reference is a general draw with the benchmark molecules "
        "removed, matching how the arms were built; at 10,000 and 50,000 no such draw was "
        "pretrained, so the plain general draws are used, a choice that moves every point by at "
        "most 0.012. General PubChem sits at the far right by construction, at zero on the "
        "vertical axis, and no corpus closer to the benchmark reaches it. Read the correlation "
        "carefully: with seven corpora, the test has little power, so this figure shows no "
        "relationship rather than establishing that none exists. What it does establish is the "
        "simpler statement the axes make directly, that the closest corpus is not the best one "
        "and that the furthest is not beaten."
    )
    print(save(fig, "alignment_vs_score", caption=caption))
    print(
        f"  seven corpora: r={r_arms:+.3f} p={p_arms:.3f} | with PubChem: r={r_all:+.3f} p={p_all:.3f}"
    )
    for label, dist, mean, half, _c, _m in points:
        print(f"  {label:<36} {dist:6.1f} g/mol   {mean:+.3f} ± {half:.3f}")


if __name__ == "__main__":
    main()
