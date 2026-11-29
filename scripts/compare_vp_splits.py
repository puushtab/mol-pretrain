"""Vapour pressure on the frozen splits and on the repaired ones, side by side.

    .venv/bin/python scripts/evaluate.py runs/finetune_vp_clustered \
        --baseline chemprop_descriptors --baseline scratch
    .venv/bin/python scripts/compare_vp_splits.py

The frozen scaffold splits never put a ring-free molecule in a test fold, and
those are 47 per cent of this benchmark and its volatile end. The repaired
splits (configs/tasks/vapor_pressure_clustered.yaml) break the oversized
scaffold groups into clusters of similar molecules, so the same chemistry is
tested that the benchmark actually contains.

Both readings are printed together, because the repair is a second reading and
not a replacement: a conclusion that only holds on one of them is a conclusion
about the split, not about the corpus.

Writes docs/results/per-run/vapour-pressure-split-comparison.md.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "per-run" / "vapour-pressure-split-comparison.md"
PUBCHEM_10K = ["pubchem_n10000_s0", "pubchem_n10000_s1"]
PUBCHEM_25K = ["pubchem_n25000_s0", "pubchem_n25000_s1"] + [
    f"pubchem_noleak_n25000_s{i}" for i in range(3)
]
PUBCHEM_50K = ["pubchem_n50000_s0", "pubchem_n50000_s1"]
# (label, the arm or arms, what it is measured against)
CONTRASTS = [
    ("Pyrfume odorants 8,319", ["pyrfume_noleakskel_n8319_s0"], PUBCHEM_10K),
    ("PubChem volatile-like 10k", ["pubchem_volatilelike_noleakskel_n10000_s0"], PUBCHEM_10K),
    ("PubChem volatile-like 25k", ["pubchem_volatilelike_noleakskel_n25000_s0"], PUBCHEM_25K),
    ("PubChem volatile-like 50k", ["pubchem_volatilelike_noleakskel_n50000_s0"], PUBCHEM_50K),
    ("COCONUT 25k", [f"coconut_noleakskel_n25000_s{i}" for i in range(3)], PUBCHEM_25K),
    ("ZINC NP-like 25k", [f"zinc_nplike_noleak_n25000_s{i}" for i in range(3)], PUBCHEM_25K),
    ("ZINC general 25k", [f"zinc_general_noleak_n25000_s{i}" for i in range(3)], PUBCHEM_25K),
]
AGAINST_REFERENCES = [
    ("PubChem 25k vs no pretraining", PUBCHEM_25K, ["scratch"]),
    ("PubChem 25k vs Chemprop + descriptors", PUBCHEM_25K, ["chemprop_descriptors"]),
    ("released vs PubChem 25k", ["released"], PUBCHEM_25K),
    ("two PubChem 25k draws (the noise floor)", ["pubchem_n25000_s0"], ["pubchem_n25000_s1"]),
]
BUDGETS = [(100.0, "100"), (500.0, "500"), (1000.0, "1,000"), (-1.0, "all")]


def load(directory: str, task: str) -> pl.DataFrame:
    path = ROOT / "runs" / directory / "results_per_run.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; score that directory with scripts/evaluate.py first")
    frame = pl.read_csv(path, infer_schema_length=100000)
    return frame.filter(pl.col("task") == task).with_columns(
        pl.col("label_count").fill_null(-1.0).alias("budget")
    )


def per_split(frame: pl.DataFrame, arms: list[str], budget: float) -> pl.DataFrame:
    return (
        frame.filter(pl.col("arm").is_in(arms) & (pl.col("budget") == budget))
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def contrast(frame, arms_a, arms_b, budget) -> str:
    joined = per_split(frame, arms_a, budget).join(
        per_split(frame, arms_b, budget), on="seed", suffix="_b"
    )
    if joined.height < 2:
        return "—"
    # RMSE is lower-is-better, so the reference minus the arm makes + mean better.
    values = (joined["v_b"] - joined["v"]).to_numpy()
    n = len(values)
    mean = values.mean()
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5
    mark = " **✓**" if abs(mean) > half else ""
    return f"{mean:+.3f} ± {half:.3f}{mark}"


def table(title: str, rows: list[tuple[str, list[str], list[str]]], frozen, repaired) -> list[str]:
    out = [f"### {title}", ""]
    out.append(
        "| Contrast | Splits | " + " | ".join(f"{label} labels" for _b, label in BUDGETS) + " |"
    )
    out.append("|---|---|" + "---|" * len(BUDGETS))
    for name, arms, reference in rows:
        for which, frame in (("frozen", frozen), ("repaired", repaired)):
            cells = [contrast(frame, arms, reference, budget) for budget, _l in BUDGETS]
            first = name if which == "frozen" else ""
            out.append(f"| {first} | {which} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def main() -> None:
    frozen = load("finetune_bench", "vapor_pressure")
    repaired = load("finetune_vp_clustered", "vapor_pressure_clustered")
    arms_done = repaired["arm"].n_unique()
    cells = repaired.height
    lines = [
        "# Vapour pressure: frozen splits against repaired splits",
        "",
        "Every contrast is paired over the ten splits, in RMSE, with the sign flipped so that "
        "**positive means the first named side is better**. ✓ marks an interval that excludes zero.",
        "",
        "The repaired splits come from `configs/tasks/vapor_pressure_clustered.yaml`: the oversized "
        "scaffold groups are broken into clusters of similar molecules, so ring-free molecules "
        "(47 per cent of this benchmark, and its volatile end) reach the test fold. Molecules ever "
        "tested goes from 755 of 2,368 to 1,618, and the overlap between two training folds from "
        "0.82 to 0.66.",
        "",
        f"Scored from {cells} cells over {arms_done} arms.",
        "",
    ]
    lines += table(
        "Does a specialised corpus beat general PubChem of the same size?",
        CONTRASTS,
        frozen,
        repaired,
    )
    lines += table("The references", AGAINST_REFERENCES, frozen, repaired)
    lines += [
        "## How to read it",
        "",
        "A row whose two lines agree is a result about the corpus. A row whose two lines disagree "
        "was a result about the split.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwritten to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
