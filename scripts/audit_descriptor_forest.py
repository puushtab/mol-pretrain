"""Is the descriptor baseline under-using its descriptors? A one-off check.

    .venv-train/bin/python scripts/audit_descriptor_forest.py

Chemprop + descriptors scores below a random forest on Morgan fingerprints on
biological origin, which is suspicious on its face: the descriptors are 1,613
numbers computed from the same structure. Two readings predict different
things. If the descriptors simply carry less of this task than substructure
bits do, a forest fitted on the descriptors alone will also trail the Morgan
forest. If the network is failing to use them, the descriptor forest will not.

So: the same forest, the same splits, the same label draws (training plus
validation labels, as the protocol forest uses), on the cached Mordred
descriptors, cleaned exactly as the network sees them. Biological origin at
5,000 labels and vapour pressure (repaired splits) at all labels.

Prints a table and writes docs/results/per-run/descriptor-forest.csv. It is a
diagnostic and is not an arm of the campaign.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import mordred_descriptors, usable_descriptors  # noqa: E402
from natural_compounds.chem import fingerprint_matrix  # noqa: E402
from natural_compounds.config import load_config  # noqa: E402
from natural_compounds.paths import DATA_PROCESSED, ROOT, resolve_source  # noqa: E402
from natural_compounds.splits import label_budget  # noqa: E402

OUT = ROOT / "docs" / "results" / "per-run" / "descriptor-forest.csv"
CELLS = [
    ("np_origin_plant", 5000),
    ("np_origin_bacterial", 5000),
    ("vapor_pressure_clustered", None),
]
TREES = 500


def main() -> None:
    rows = []
    for task, count in CELLS:
        cfg = load_config(ROOT / "configs" / "tasks" / f"{task}.yaml")
        frame = pd.read_csv(resolve_source(cfg["source"]))
        smiles = frame[cfg["smiles_column"]].astype(str).tolist()
        target = frame[cfg["target_columns"][0]].to_numpy(dtype=np.float64)
        classification = cfg["task_type"] == "classification"
        prints, keep = fingerprint_matrix(smiles)
        morgan = np.zeros((len(smiles), prints.shape[1]))
        morgan[keep] = prints
        raw = mordred_descriptors(task, smiles)
        for seed in cfg["seeds"]:
            split = json.loads((DATA_PROCESSED / "splits" / task / f"seed{seed}.json").read_text())
            train, val = label_budget(
                [i for i in split["train"] if keep[i]],
                [i for i in split["val"] if keep[i]],
                count,
                seed,
                classes=target if classification else None,
            )
            fit_idx = np.concatenate([train, val])
            test_idx = np.asarray([i for i in split["test"] if keep[i]])
            # Cleaned on the labelled rows only, as the network's copy is.
            descriptors = usable_descriptors(raw, fit_idx)
            for name, matrix in (("morgan", morgan), ("descriptors", descriptors)):
                if classification:
                    model = RandomForestClassifier(n_estimators=TREES, random_state=seed, n_jobs=-1)
                    scores = model.fit(matrix[fit_idx], target[fit_idx]).predict_proba(
                        matrix[test_idx]
                    )[:, 1]
                    value = roc_auc_score(target[test_idx], scores)
                else:
                    model = RandomForestRegressor(n_estimators=TREES, random_state=seed, n_jobs=-1)
                    scores = model.fit(matrix[fit_idx], target[fit_idx]).predict(matrix[test_idx])
                    value = float(np.sqrt(np.mean((scores - target[test_idx]) ** 2)))
                rows.append({"task": task, "seed": seed, "features": name, "value": value})
                print(f"  {task} split {seed} {name}: {value:.4f}", flush=True)
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.groupby(["task", "features"])["value"].agg(["mean", "std", "count"]).round(4))


if __name__ == "__main__":
    main()
