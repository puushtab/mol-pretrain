"""Does a corpus that looks more like the benchmark predict it better?

    .venv/bin/python scripts/plot_alignment_vs_score.py

Horizontal axis: how far a pretraining corpus sits from the vapour-pressure
benchmark, as the mean absolute gap between their molecular-weight percentiles
(10/25/50/75/90). Vertical axis: what that corpus scored on vapour pressure
against a general PubChem corpus of the same size, paired over the ten frozen
splits, with the sign flipped so that up is better.

If matching the benchmark's chemistry were what pretraining needs, the points
would fall from left to right and the leftmost would sit above zero. Writes
docs/figures/alignment_vs_score.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from matplotlib import font_manager
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy import stats

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/gdupuis/orcd/scratch/natural-compounds-data")
CORPORA = DATA / "processed" / "corpora"
OUT = ROOT / "docs" / "figures" / "alignment_vs_score.png"
for font in Path("/usr/share/fonts/abattis-cantarell").glob("*.otf"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams["font.family"] = "Cantarell"

BLUE, ORANGE, GREEN, INK, SOFT, GRID = (
    "#2a78d6",
    "#eb6834",
    "#1b7f5e",
    "#16181c",
    "#5c6169",
    "#e3e5e8",
)
QUANTILES = [10, 25, 50, 75, 90]
PUBCHEM_10K = ["pubchem_n10000_s0", "pubchem_n10000_s1"]
PUBCHEM_25K = ["pubchem_n25000_s0", "pubchem_n25000_s1"] + [
    f"pubchem_noleak_n25000_s{i}" for i in range(3)
]
PUBCHEM_50K = ["pubchem_n50000_s0", "pubchem_n50000_s1"]
# (label, the drawn corpora, the general-PubChem models of the same size, colour, marker)
ARMS = [
    ("Pyrfume odorants", ["pyrfume_noleakskel_n8319_s0"], PUBCHEM_10K, ORANGE, "D"),
    (
        "PubChem volatile-like 10k",
        ["pubchem_volatilelike_noleakskel_n10000_s0"],
        PUBCHEM_10K,
        BLUE,
        "o",
    ),
    (
        "PubChem volatile-like 25k",
        ["pubchem_volatilelike_noleakskel_n25000_s0"],
        PUBCHEM_25K,
        BLUE,
        "s",
    ),
    (
        "PubChem volatile-like 50k",
        ["pubchem_volatilelike_noleakskel_n50000_s0"],
        PUBCHEM_50K,
        BLUE,
        "X",
    ),
    (
        "ZINC natural-product-like",
        [f"zinc_nplike_noleak_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        GREEN,
        "^",
    ),
    (
        "ZINC general",
        [f"zinc_general_noleak_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        GREEN,
        "v",
    ),
    (
        "COCONUT natural products",
        [f"coconut_noleakskel_n25000_s{i}" for i in range(3)],
        PUBCHEM_25K,
        ORANGE,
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


def distance(run: str, reference: np.ndarray) -> float:
    frame = pl.read_csv(CORPORA / f"{run}.csv")
    return float(
        np.abs(np.percentile(weights(frame["smiles"].to_list()), QUANTILES) - reference).mean()
    )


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


def contrast(frame, arms_a, arms_b) -> tuple[float, float]:
    joined = per_split(frame, arms_a).join(per_split(frame, arms_b), on="seed", suffix="_b")
    values = ((joined["v"] - joined["v_b"]) * -1.0).to_numpy()
    n = len(values)
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


scores = pl.read_csv(
    ROOT / "runs" / "finetune_bench" / "results_per_run.csv", infer_schema_length=100000
).with_columns(pl.col("label_count").fill_null(-1.0).alias("budget"))
reference = benchmark_percentiles()
points = []
for label, runs, pubchem, colour, marker in ARMS:
    drawn = [r for r in runs if (CORPORA / f"{r}.csv").exists()]
    mean, half = contrast(scores, drawn, pubchem)
    points.append((label, distance(drawn[0], reference), mean, half, colour, marker))
pubchem_distance = distance("pubchem_n25000_s0", reference)
floor_mean, floor_half = contrast(scores, [PUBCHEM_25K[0]], [PUBCHEM_25K[1]])

x = np.array([p[1] for p in points])
y = np.array([p[2] for p in points])
r_six, p_six = stats.pearsonr(x, y)
r_all, p_all = stats.pearsonr(np.append(x, pubchem_distance), np.append(y, 0.0))

fig, ax = plt.subplots(figsize=(6.9, 3.5))
fig.subplots_adjust(left=0.1, right=0.985, top=0.80, bottom=0.145)
ax.axhspan(-abs(floor_half), abs(floor_half), color=GRID, lw=0, zorder=1)
ax.axhline(0, color=INK, lw=1.1, zorder=2)
# Placed by hand: the points are close together on the left and the labels would
# otherwise sit on top of each other. (x offset, y offset, alignment) per corpus.
PLACES = {
    "Pyrfume odorants": (-9, 2, "right"),
    "PubChem volatile-like 10k": (0, -20, "center"),
    "PubChem volatile-like 25k": (9, 4, "left"),
    "ZINC natural-product-like": (9, 0, "left"),
    "ZINC general": (9, -2, "left"),
    "COCONUT natural products": (-9, 0, "right"),
    "PubChem volatile-like 50k": (10, 0, "left"),
}
for label, dist, mean, half, colour, marker in points:
    ax.errorbar(
        dist,
        mean,
        yerr=half,
        fmt=marker,
        color=colour,
        ms=7,
        lw=1.5,
        mec="white",
        mew=0.8,
        zorder=3,
    )
    dx, dy, align = PLACES[label]
    ax.annotate(
        label,
        xy=(dist, mean),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.4,
        color=INK,
        ha=align,
        va="center",
    )
ax.scatter([pubchem_distance], [0], s=90, marker="*", color=INK, zorder=4)
ax.annotate(
    "general PubChem\n(the reference, and the winner)",
    xy=(pubchem_distance, 0),
    xytext=(0, 14),
    textcoords="offset points",
    fontsize=7.6,
    fontweight="bold",
    color=INK,
    ha="center",
)
ax.set_xlabel(
    "how far the pretraining corpus sits from the benchmark\n"
    "(mean gap between molecular-weight percentiles, g/mol) →   further",
    fontsize=8,
    color=SOFT,
)
ax.set_ylabel("better on vapour pressure →\n(RMSE against general PubChem)", fontsize=8, color=SOFT)
ax.tick_params(labelsize=7.6, colors=SOFT)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bdbdb8")
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.set_ylim(-0.52, 0.14)
ax.set_xlim(-8, 330)
fig.text(
    0.012,
    0.965,
    "Corpora that look more like the benchmark do not predict it better",
    fontsize=11,
    fontweight="bold",
    color=INK,
    va="top",
)
fig.text(
    0.012,
    0.905,
    f"Every corpus sits below general PubChem, which is itself far from the benchmark. Among the seven "
    f"specialised corpora r = {r_six:+.2f} (p = {p_six:.2f});\nwith general PubChem added r = {r_all:+.2f} "
    f"(p = {p_all:.2f}). Grey band: how far apart two general PubChem draws land on the same splits.",
    fontsize=7.6,
    color=SOFT,
    va="top",
)
fig.savefig(OUT, dpi=400, facecolor="white")
print(f"{OUT}")
print(
    f"  specialised corpora: r={r_six:+.3f} p={p_six:.3f} | adding PubChem: r={r_all:+.3f} p={p_all:.3f}"
)
for label, dist, mean, half, _c, _m in points:
    print(f"  {label:<28} distance {dist:6.1f}   score {mean:+.3f} ± {half:.3f}")
