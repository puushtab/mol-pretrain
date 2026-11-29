"""Fetch Pyrfume's master list of odorant molecules, pinned to one commit.

    uv run python scripts/fetch_pyrfume.py            # download, check, write the SMILES list
    uv run python scripts/fetch_pyrfume.py --verify   # check what is already on disk

Pyrfume (https://pyrfume.org, MIT licence) collects published olfaction
datasets. Its own `molecules/molecules.csv` is the union of every molecule that
appears in an archive carrying odour data: 39 datasets, 10,299 molecules, built
by the project's `molecules/main.py`. The large general-chemistry archives it
also hosts (FooDB, FlavorDB, KNApSAcK, T3DB) are not in that list, which is the
reason it is used here: these are molecules somebody smelled and reported on.

That makes it a corpus of ODORANTS, which is a proxy for volatility and not a
measurement of it. A molecule has to reach the nose to be smelled, so the list
is strongly enriched in volatile compounds, but it also holds a tail of heavy
and involatile ones (5 percent are above 322 g/mol).

Three files are written under data/raw/pyrfume/:

    molecules.csv            as downloaded, never edited
    usage.csv                which of the 39 datasets each molecule is in
    pyrfume_odorants.smiles  the IsomericSMILES column, one per line, in file
                             order, without the one row that has no structure

The last one exists because the corpus cache reads either a CSV column or a
SMILES list, and its canonicaliser does not accept a missing value. Writing the
list here keeps the cache code as every earlier corpus used it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from natural_compounds.paths import DATA_RAW

COMMIT = "8054ea98ed675005ec10e67359902f500e4911b0"  # pyrfume-data main, 25 September 2025
BASE = f"https://raw.githubusercontent.com/pyrfume/pyrfume-data/{COMMIT}/molecules"
EXPECTED = {
    "molecules.csv": "37b6bfac246f966e20e3acc98d2d1ed3098b0d22f6ca07061060fb6fb32ce958",
    "usage.csv": "1d310365a314ba1b6b1ab5808db6bb61e6f2b9502a3a19c5630105fc01404aa7",
}
TARGET = DATA_RAW / "pyrfume"
SMILES_LIST = "pyrfume_odorants.smiles"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str) -> Path:
    path = TARGET / name
    if path.exists() and digest(path) == EXPECTED[name]:
        print(f"  {name}: present, digest matches")
        return path
    # A generic client name: nothing about this project or its user goes upstream.
    request = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(request, timeout=120) as response:
        staging = path.with_suffix(path.suffix + ".partial")
        staging.write_bytes(response.read())
    found = digest(staging)
    if found != EXPECTED[name]:
        staging.unlink()
        raise SystemExit(f"{name}: digest {found} is not the pinned {EXPECTED[name]}")
    staging.replace(path)
    print(f"  {name}: downloaded, digest matches")
    return path


def write_smiles_list(molecules: Path) -> dict:
    with molecules.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    smiles = [row["IsomericSMILES"].strip() for row in rows if row["IsomericSMILES"].strip()]
    out = TARGET / SMILES_LIST
    out.write_text("\n".join(smiles) + "\n")
    return {
        "rows": len(rows),
        "without_structure": len(rows) - len(smiles),
        "smiles_written": len(smiles),
        "smiles_list_sha256": digest(out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="check the files on disk, fetch nothing"
    )
    args = parser.parse_args()

    if args.verify:
        for name, expected in EXPECTED.items():
            path = TARGET / name
            state = (
                "missing"
                if not path.exists()
                else ("ok" if digest(path) == expected else "DIFFERS")
            )
            print(f"  {name}: {state}")
            if state != "ok":
                raise SystemExit(1)
        return

    TARGET.mkdir(parents=True, exist_ok=True)
    molecules = fetch("molecules.csv")
    fetch("usage.csv")
    counts = write_smiles_list(molecules)
    provenance = {
        "source": "https://github.com/pyrfume/pyrfume-data",
        "commit": COMMIT,
        "licence": "MIT",
        "files": EXPECTED,
        **counts,
        "fetched": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (TARGET / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"  {SMILES_LIST}: {counts['smiles_written']} molecules "
        f"({counts['without_structure']} row without a structure left out)"
    )


if __name__ == "__main__":
    main()
