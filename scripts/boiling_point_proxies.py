"""Which cheap quantity predicts vapour pressure best, and the Joback trap.

    ~/thermoenv/bin/python scripts/boiling_point_proxies.py

Checks the numbers behind Leonard's DSSTox proposal of 29 November 2026 on our
own benchmark: an estimated boiling point explains far more of log10 vapour
pressure than molecular weight does, which is the reason to select a corpus on
it rather than on a weight cut-off.

It also checks the trap he found. Joback returns a number even when it could
not fragment the molecule, and a failed fragmentation underestimates the
boiling point, so the molecule enters a low-boiling selection precisely because
the calculation failed. The fix is to filter on the fragmentation status, not
on whether a number came back.

`thermo` is deliberately not a project dependency: nothing in the pipeline
imports it and the cluster environments are slow to build. Make a throwaway
environment, as scripts/md2doc.py does for its own tools:

    uv venv ~/thermoenv && uv pip install --python ~/thermoenv/bin/python \
        thermo rdkit numpy pandas
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(
    "/home/gdupuis/orcd/scratch/natural-compounds-data/processed/np_tasks/vapor_pressure.csv"
)


def main() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    from thermo import Joback

    RDLogger.DisableLog("rdApp.*")
    frame = pd.read_csv(SOURCE)
    target = frame["log10_vp_mmhg"].to_numpy()
    smiles = frame["smiles"].astype(str).tolist()

    boiling, status_ok, columns = (
        [],
        [],
        {"molecular weight": [], "heavy atoms": [], "clogP": [], "H-bond donors": []},
    )
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        columns["molecular weight"].append(Descriptors.MolWt(mol) if mol else np.nan)
        columns["heavy atoms"].append(mol.GetNumHeavyAtoms() if mol else np.nan)
        columns["clogP"].append(Crippen.MolLogP(mol) if mol else np.nan)
        columns["H-bond donors"].append(rdMolDescriptors.CalcNumHBD(mol) if mol else np.nan)
        try:
            joback = Joback(text)
            value = joback.Tb(joback.counts)
            boiling.append(float(value) if value is not None else np.nan)
            status_ok.append(joback.status == "OK")
        except Exception:  # noqa: BLE001 - a molecule thermo cannot read is a failure like any other
            boiling.append(np.nan)
            status_ok.append(False)

    boiling = np.array(boiling, dtype=float)
    ok = np.array(status_ok)
    usable = np.isfinite(boiling) & np.isfinite(target)

    print(f"{len(smiles)} molecules")
    print(
        f"  Joback returned a number for {np.isfinite(boiling).sum()} ({np.isfinite(boiling).mean():.1%})"
    )
    print(f"  fragmentation status valid for {ok.sum()} ({ok.mean():.1%})")

    def r2(values: np.ndarray, mask: np.ndarray) -> float:
        good = mask & np.isfinite(values)
        return float(np.corrcoef(values[good], target[good])[0, 1] ** 2)

    print(f"\nR2 against log10 vapour pressure (n = {usable.sum()}):")
    print(f"  Joback boiling point   {r2(boiling, usable):.3f}")
    for name, values in columns.items():
        print(f"  {name:<22} {r2(np.array(values, dtype=float), usable):.3f}")

    valid = usable & ok
    print(f"\nrestricted to a valid fragmentation status (n = {valid.sum()}):")
    print(f"  Joback boiling point   {r2(boiling, valid):.3f}")
    print(
        f"  molecular weight       {r2(np.array(columns['molecular weight'], dtype=float), valid):.3f}"
    )

    cutoff = float(np.nanpercentile(boiling[usable], 10))
    lowest = usable & (boiling <= cutoff)
    print(f"\nthe trap: the lowest Joback decile is Tb <= {cutoff:.0f} K, {lowest.sum()} molecules")
    print(
        f"  fragmentation valid there: {ok[lowest].mean():.1%}, against {ok[usable].mean():.1%} overall"
    )
    print("  A failed fragmentation underestimates the boiling point, so it pulls the molecule")
    print("  into the selection. Select on the status, not on whether a number came back.")


if __name__ == "__main__":
    main()
