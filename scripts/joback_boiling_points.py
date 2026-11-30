"""Estimated boiling point of a cached corpus, as a sidecar.

    ~/thermoenv/bin/python scripts/joback_boiling_points.py configs/corpora/pubchem.yaml --nproc 16

`prepare_corpus.py` reads this for any corpus whose config carries
`filter.joback_bottom_quantile`: the volatile arm keeps the molecules with the
lowest estimated boiling point, which is a far better proxy for volatility than
a weight cut-off. Measured on our own benchmark by
`scripts/boiling_point_proxies.py`: an estimated boiling point explains 0.83 of
the variance in log10 vapour pressure, and 0.88 once molecules with an invalid
fragmentation are dropped, against 0.55 for molecular weight.

Two columns per molecule:

    joback_tb       estimated normal boiling point, K
    joback_valid    1 when Joback could fragment the whole molecule, else 0

The second column is the point of this script. Joback returns a number even
when it has not matched every atom, and an incomplete fragmentation
UNDERESTIMATES the boiling point, so the molecule enters a low-boiling
selection precisely because the calculation failed. On our benchmark the status
is valid for 90 per cent of molecules overall but only 78 per cent of the
lowest decile. Any selection has to filter on the status, not on whether a
number came back. Léonard found this; the numbers above are our check of it.

`thermo` is deliberately not a project dependency: nothing in the pipeline
imports it, the cluster environments are slow to build, and this sidecar is
written once and then read by code that needs no thermo at all. Make a
throwaway environment:

    uv venv ~/thermoenv && uv pip install --python ~/thermoenv/bin/python thermo rdkit polars

A sidecar keyed on `source_row`, not a cache column, for the reason
`connectivity_keys.py` gives: the pubchem cache has produced every Stage C
encoder and rewriting it would alter the file they were drawn from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from natural_compounds.cache import cache_dir, load, resolve  # noqa: E402
from natural_compounds.config import load_config  # noqa: E402


def sidecar_path(corpus: str) -> Path:
    return cache_dir() / f"{corpus}.joback.parquet"


def manifest_path(corpus: str) -> Path:
    return cache_dir() / f"{corpus}.joback.manifest.json"


def _chunk(args: tuple[list[str], list[int]]) -> list[tuple[int, float | None, int]]:
    from rdkit import RDLogger
    from thermo import Joback

    RDLogger.DisableLog("rdApp.*")
    smiles, rows = args
    out = []
    for text, row in zip(smiles, rows, strict=True):
        try:
            joback = Joback(text)
            value = joback.Tb(joback.counts)
            out.append(
                (row, float(value) if value is not None else None, int(joback.status == "OK"))
            )
        except Exception:  # noqa: BLE001 - a molecule thermo cannot read is a failure like any other
            out.append((row, None, 0))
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
    out = sidecar_path(cache)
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
            if n % 50 == 0 or n == len(batches):
                print(f"  {n}/{len(batches)} chunks", flush=True)

    collected.sort(key=lambda row: row[0])
    table = pl.DataFrame(
        collected,
        schema={"source_row": pl.Int64, "joback_tb": pl.Float64, "joback_valid": pl.Int64},
        orient="row",
    )
    staging = out.with_suffix(".parquet.partial")
    table.write_parquet(staging)
    staging.replace(out)

    usable = table.filter(pl.col("joback_tb").is_not_null() & (pl.col("joback_valid") == 1))
    manifest = {
        "cache": cache,
        "molecules": len(table),
        "with_a_number": int(table["joback_tb"].is_not_null().sum()),
        "fragmentation_valid": int(table["joback_valid"].sum()),
        "eligible": len(usable),
        "tb_deciles_of_eligible": [
            round(float(usable["joback_tb"].quantile(q / 10)), 1) for q in range(1, 10)
        ],
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest_path(cache).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}")
    print(
        f"  {manifest['molecules']:,} molecules, {manifest['fragmentation_valid']:,} with a valid "
        f"fragmentation ({manifest['fragmentation_valid'] / manifest['molecules']:.1%})"
    )
    print(
        f"  lowest decile of the eligible molecules: Tb <= {manifest['tb_deciles_of_eligible'][0]} K"
    )


if __name__ == "__main__":
    main()
