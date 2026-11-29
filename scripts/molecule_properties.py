"""Write whole-molecule properties of a cached corpus, as a sidecar.

    uv run python scripts/molecule_properties.py configs/corpora/pubchem.yaml --nproc 16

`prepare_corpus.py` reads this for any corpus whose config carries
`filter.properties`: the volatile-like PubChem arm keeps the molecules that are
light, neutral and no more polar than known odorants.

Six numbers per molecule, all from RDKit and all cheap:

    mol_weight      average molecular weight, g/mol
    h_donors        hydrogen-bond donors
    h_acceptors     hydrogen-bond acceptors
    tpsa            topological polar surface area, square angstroms
    logp            Crippen log P
    charged_atoms   atoms carrying a formal charge
    rings           ring count

They are the properties that decide whether a molecule can leave a liquid: how
heavy it is, and how strongly it holds on to its neighbours through hydrogen
bonds and charge. None of them is a measured vapour pressure, and nothing here
reads a benchmark.

A sidecar and not a column, keyed on `source_row`, for the reason
`connectivity_keys.py` gives: the pubchem cache has produced finished encoders
and rewriting it would alter the file they were drawn from.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import polars as pl

from natural_compounds.cache import load, properties_manifest_path, properties_path, resolve
from natural_compounds.config import load_config

COLUMNS = {
    "source_row": pl.Int64,
    "mol_weight": pl.Float64,
    "h_donors": pl.Int64,
    "h_acceptors": pl.Int64,
    "tpsa": pl.Float64,
    "logp": pl.Float64,
    "charged_atoms": pl.Int64,
    "rings": pl.Int64,
}


def _chunk(args: tuple[list[str], list[int]]) -> list[tuple]:
    # Imported inside the worker, as in connectivity_keys.py: RDKit is not cheap
    # to fork with and each process needs its own logger silenced.
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    smiles, rows = args
    out = []
    for s, row in zip(smiles, rows, strict=True):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((row, None, None, None, None, None, None, None))
            continue
        out.append(
            (
                row,
                float(Descriptors.MolWt(mol)),
                int(rdMolDescriptors.CalcNumHBD(mol)),
                int(rdMolDescriptors.CalcNumHBA(mol)),
                float(rdMolDescriptors.CalcTPSA(mol)),
                float(Crippen.MolLogP(mol)),
                int(sum(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms())),
                int(rdMolDescriptors.CalcNumRings(mol)),
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_config", type=Path)
    parser.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--force", action="store_true", help="rewrite an existing sidecar")
    args = parser.parse_args()

    cfg = load_config(args.corpus_config)
    cache = resolve(cfg)
    out = properties_path(cache)
    if out.exists() and not args.force:
        print(f"{out} already holds {len(pl.read_parquet(out))} rows; pass --force to rewrite")
        return

    frame = load(cache)
    smiles = frame["smiles"].to_list()
    rows = frame["source_row"].to_list()
    print(f"{cache}: {len(smiles)} molecules on {args.nproc} process(es)", flush=True)

    batches = [
        (smiles[i : i + args.chunk], rows[i : i + args.chunk])
        for i in range(0, len(smiles), args.chunk)
    ]
    collected: list[tuple] = []
    with Pool(args.nproc) as pool:
        for n, part in enumerate(pool.imap(_chunk, batches), start=1):
            collected.extend(part)
            if n % 100 == 0 or n == len(batches):
                print(f"  {n}/{len(batches)} chunks", flush=True)

    collected.sort(key=lambda row: row[0])
    table = pl.DataFrame(collected, schema=COLUMNS, orient="row")
    staging = out.with_suffix(".parquet.partial")
    table.write_parquet(staging)
    staging.replace(out)

    unreadable = int(table["mol_weight"].is_null().sum())
    manifest = {
        "cache": cache,
        "molecules": len(table),
        "unreadable": unreadable,
        "columns": list(COLUMNS),
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    properties_manifest_path(cache).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}: {len(table)} rows, {unreadable} unreadable")


if __name__ == "__main__":
    main()
