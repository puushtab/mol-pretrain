"""Does pretraining exposure explain a corpus contrast? Re-score without it.

    .venv/bin/python scripts/exposure_rescore.py

A corpus contrast is unfair when the two sides have seen different amounts of
the benchmark during pretraining. That is the case for the volatile arms: they
were drawn with the vapour-pressure molecules removed, while the general
PubChem corpora they are compared against never were, so the reference has seen
molecules the arm has not. The bias runs against the specialised arm, which is
exactly the direction that would manufacture a null.

This re-scores each contrast twice: once on the whole test fold, and once on
the test molecules that NEITHER side had in its pretraining corpus. If the two
agree, exposure is not what produced the result.

Matching is on the stereochemistry-free connectivity key, the same key the
exclusion used. Reads predictions directly, so it needs no re-run.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import yaml
from scipy import stats

from natural_compounds.chem import connectivity_key
from natural_compounds.paths import DATA_PROCESSED, ROOT, resolve_source

CORPORA = DATA_PROCESSED / "corpora"
RUNS = ROOT / "runs" / "finetune_bench"
PUBCHEM_10K = ["pubchem_n10000_s0", "pubchem_n10000_s1"]
PUBCHEM_25K = ["pubchem_n25000_s0", "pubchem_n25000_s1"] + [
    f"pubchem_noleak_n25000_s{i}" for i in range(3)
]
PUBCHEM_50K = ["pubchem_n50000_s0", "pubchem_n50000_s1"]
CONTRASTS = [
    ("Pyrfume 8,319", "pyrfume_noleakskel_n8319_s0", PUBCHEM_10K),
    ("PubChem volatile-like 10k", "pubchem_volatilelike_noleakskel_n10000_s0", PUBCHEM_10K),
    ("PubChem volatile-like 25k", "pubchem_volatilelike_noleakskel_n25000_s0", PUBCHEM_25K),
    ("PubChem volatile-like 50k", "pubchem_volatilelike_noleakskel_n50000_s0", PUBCHEM_50K),
]


def corpus_keys(arm: str) -> set[str]:
    frame = pl.read_csv(CORPORA / f"{arm}.csv")
    return {k for k in (connectivity_key(s) for s in frame["smiles"].to_list()) if k}


def rmse(arm: str, seed: int, keep: set[int]) -> float | None:
    path = RUNS / f"{arm}__vapor_pressure__split{seed}__nall" / "predictions.csv"
    if not path.exists():
        return None
    frame = pl.read_csv(path).filter(pl.col("row_index").is_in(list(keep)))
    if frame.height == 0:
        return None
    return float(np.sqrt(((frame["y_true"] - frame["y_pred"]) ** 2).mean()))


def interval(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "tasks" / "vapor_pressure.yaml").read_text())
    frame = pl.read_csv(resolve_source(config["source"]))
    keys = [connectivity_key(str(s)) for s in frame[config["smiles_column"]].to_list()]
    everything = set(range(len(keys)))

    print("Exposure of each corpus to the vapour-pressure benchmark, on the connectivity key:")
    for name, arm, reference in CONTRASTS:
        arm_seen = corpus_keys(arm)
        ref_seen: set[str] = set().union(*(corpus_keys(r) for r in reference))
        print(
            f"  {name:<26} arm {sum(1 for k in keys if k in arm_seen):>4}"
            f"   its reference {sum(1 for k in keys if k in ref_seen):>4}"
        )

    print(f"\n{'contrast':<28}{'whole test fold':>20}{'molecules nobody saw':>26}")
    for name, arm, reference in CONTRASTS:
        excluded = corpus_keys(arm) | set().union(*(corpus_keys(r) for r in reference))
        clean = {i for i, k in enumerate(keys) if k and k not in excluded}
        rows = []
        for which in (everything, clean):
            paired = []
            for seed in range(10):
                mine = rmse(arm, seed, which)
                theirs = [rmse(r, seed, which) for r in reference]
                if mine is None or any(t is None for t in theirs):
                    continue
                # RMSE is lower-is-better, so the reference minus the arm makes + mean better.
                paired.append(float(np.mean(theirs)) - mine)
            rows.append(interval(np.array(paired)) if paired else (float("nan"), float("nan")))
        (m_all, h_all), (m_clean, h_clean) = rows
        print(
            f"  {name:<26}{m_all:+.3f} ± {h_all:.3f}      {m_clean:+.3f} ± {h_clean:.3f}"
            f"   ({len(clean)} of {len(keys)})"
        )
    print("\nIf the two columns agree, the exposure asymmetry did not produce the result.")


if __name__ == "__main__":
    main()
