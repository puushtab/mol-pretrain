"""How far apart two measurements of the same molecule are, in each benchmark.

    NC_DATA_DIR=... .venv-train/bin/python scripts/label_noise.py

Every score in this project is read against the split noise, the draw noise and
the seed noise, which `scripts/plot_noise_budget.py` measures. All of those are
properties of the *models*. This script measures the one that is a property of
the *data*: how much the labels themselves disagree.

The question it answers is the aleatoric one. If the same molecule was measured
twice and the two numbers differ, nothing about the structure explains the gap,
so no model can predict both. The spread of those repeats is the smallest error
any model can reach on the benchmark, and it is the yardstick that says whether
a benchmark still has anything left to win.

THE EVIDENCE IS NOT THE SAME KIND IN EVERY BENCHMARK, and the `kind` field of
every record says which it is. They are not interchangeable and must never be
pooled into one number:

    repeat measurements   the same compound assayed against the same target in
                          different papers (PTP1B, from the NPASS records the
                          labels were built from). The strongest evidence here:
                          two laboratories, one molecule.
    duplicate rows        the same structure appearing twice in the benchmark
                          file itself, each row carrying whatever its source
                          reported (ESOL, BBBP). A free replicate the curators
                          left in.
    source duplicates     the same structure twice in the curated source table
                          the benchmark was built from, with salt and solvate
                          rows excluded because those are a different substance
                          sharing one structure (vapour pressure).
    stereoisomers         molecules identical once stereochemistry is removed
                          (lipophilicity). An UPPER bound, not a replicate: a
                          model that reads chiral tags can tell them apart, and
                          enantiomers genuinely differ in a chiral assay. Kept
                          separate for that reason and never called noise
                          without the caveat.
    contested label       a classification label the data contradicts: a
                          structure carrying both classes (BBBP), or a natural
                          product COCONUT reports from more than one kingdom so
                          that the benchmark's priority rule had to choose
                          (biological origin). A share, not an error in the
                          label's units, so it is never drawn on an axis with
                          the regression numbers.

Nothing here is a model result and nothing here depends on a run.

Writes docs/results/per-run/label-noise.json.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import statistics
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from natural_compounds.paths import DATA_PROCESSED, DATA_RAW, ROOT  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUT = ROOT / "docs" / "results" / "per-run" / "label-noise.json"
BOOTSTRAP = 2000
SEED = 0

NPASS = DATA_RAW / "npass_activities" / "NPASSv2.0_activities.txt"
OPERA = DATA_RAW / "opera_archive" / "OPERA_Data.zip"
COCONUT_DB = DATA_RAW / "coconut_db"
ORIGIN_SOURCES = DATA_RAW / "np_candidates" / "coconut_origin"

PTP1B_TARGET = "NPT178"  # PTP1B, UniProt P18031


# --------------------------------------------------------------------------
# statistics


def molecule_sd(groups: list[list[float]]) -> float:
    """The spread of one measurement around its molecule's value.

    Each molecule counts once, however many times it was measured. The
    degrees-of-freedom weighting that pooling uses answers a different
    question — how much do two records of a much-measured compound disagree —
    and in PTP1B three compounds carry 101 of the 166 degrees of freedom, so
    the two numbers are not interchangeable.

    Within a molecule the spread is the ddof=1 variance, not the deviation
    about the group's own centre: a centre estimated from the same two numbers
    sits between them and understates the spread by a factor of root two.

    This is NOT a bound on a model's error. Where a benchmark's label is itself
    an average of several measurements, that label is quieter than this, and a
    model can score below it.
    """
    spreads = [statistics.variance(g) for g in groups if len(g) > 1]
    return math.sqrt(statistics.fmean(spreads)) if spreads else float("nan")


def leave_one_out(groups: list[list[float]]) -> tuple[float, float]:
    """The range the estimate moves over when any one molecule is removed.

    These estimates rest on a handful of molecules and one wide pair can carry
    most of the answer, so this says how much of it rests on a single
    molecule. It is reported beside the bootstrap, not instead of it.
    """
    if len(groups) < 3:
        return float("nan"), float("nan")
    drops = [molecule_sd(groups[:i] + groups[i + 1 :]) for i in range(len(groups))]
    return min(drops), max(drops)


def bootstrap(groups: list[list[float]], statistic=molecule_sd) -> tuple[float, float]:
    """Percentile range of the statistic, resampling whole molecules.

    Called a range and not a 95% interval on purpose. Simulated coverage of a
    known spread is about 84 per cent at eleven molecules and 93 per cent at
    eighty-two, and falls further when one molecule dominates, which is the
    case here. The resampling unit is the molecule, because measurements
    within a molecule are not exchangeable with measurements across them.
    """
    if len(groups) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(SEED)
    draws = [
        statistic([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for _ in range(BOOTSTRAP)
    ]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def share_interval(successes: int, total: int) -> tuple[float, float]:
    """Wilson 95% interval for a share, which behaves at small counts."""
    if not total:
        return float("nan"), float("nan")
    z, p, n = 1.959964, successes / total, total
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def numeric_record(name: str, unit: str, kind: str, groups: list[list[float]], note: str) -> dict:
    gaps = [max(g) - min(g) for g in groups]
    low, high = bootstrap(groups)
    drop_low, drop_high = leave_one_out(groups)
    return {
        "benchmark": name,
        "unit": unit,
        "kind": kind,
        "measure": "molecule_averaged_sd",
        "molecules": len(groups),
        # Molecules whose repeats actually differ. A repeat that is one number
        # written down twice adds a molecule to the count and nothing to the
        # estimate, so this, not `molecules`, is the evidence behind the value.
        "informative": sum(1 for g in groups if max(g) - min(g) > 0),
        "records": sum(len(g) for g in groups),
        "value": molecule_sd(groups),
        "low": low,
        "high": high,
        "without_any_one_molecule_low": drop_low,
        "without_any_one_molecule_high": drop_high,
        "median_gap": statistics.median(gaps) if gaps else float("nan"),
        "max_gap": max(gaps) if gaps else float("nan"),
        "note": note,
    }


def share_record(name: str, kind: str, hits: int, total: int, note: str) -> dict:
    low, high = share_interval(hits, total)
    return {
        "benchmark": name,
        "unit": "share of molecules",
        "kind": kind,
        "measure": "share_contested",
        "molecules": total,
        "records": hits,
        "value": hits / total if total else float("nan"),
        "low": low,
        "high": high,
        "note": note,
    }


# --------------------------------------------------------------------------
# the benchmark files themselves


def key(smiles: str, *, stereo: bool) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if not stereo:
        Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def grouped(path: Path, smiles_column: str, target: str, *, stereo: bool) -> dict[str, list]:
    frame = pd.read_csv(path)
    groups: dict[str, list] = defaultdict(list)
    for smiles, value in zip(frame[smiles_column], frame[target], strict=True):
        identity = key(str(smiles).strip(), stereo=stereo)
        if identity is not None:
            groups[identity].append(value)
    return groups


def duplicate_rows(name: str, path: Path, smiles_column: str, target: str, unit: str) -> dict:
    """A regression benchmark holding the same structure more than once."""
    groups = grouped(path, smiles_column, target, stereo=True)
    repeats = [[float(v) for v in g] for g in groups.values() if len(g) > 1]
    return numeric_record(
        name,
        unit,
        "duplicate rows",
        repeats,
        "the same canonical structure, stereochemistry included, appearing more than once in "
        "the benchmark file, each row carrying the value its own source reported",
    )


def contested_class(name: str, path: Path, smiles_column: str, target: str) -> dict:
    """A classification benchmark holding one structure under both labels.

    The share is over EVERY structure in the benchmark, not over the handful it
    happens to list twice. Only the repeated ones can be checked, so the share
    is a lower bound; dividing by the repeats instead would answer a different
    question and could not be set beside a benchmark measured on all of its
    molecules.
    """
    groups = grouped(path, smiles_column, target, stereo=True)
    unparsed = count_unparsed(path, smiles_column)
    repeats = {k: v for k, v in groups.items() if len(v) > 1}
    conflicting = sum(len(set(v)) > 1 for v in repeats.values())
    record = share_record(
        name,
        "contested label",
        conflicting,
        len(groups),
        "structures the benchmark lists more than once whose rows disagree about the class, as "
        "a share of every structure in it. A lower bound: a molecule listed once cannot be "
        "checked this way",
    )
    record["checkable"] = len(repeats)
    record["share_of_the_checkable"] = conflicting / len(repeats) if repeats else float("nan")
    record["rows_rdkit_could_not_parse"] = unparsed
    return record


def count_unparsed(path: Path, smiles_column: str) -> int:
    frame = pd.read_csv(path)
    return sum(key(str(s).strip(), stereo=True) is None for s in frame[smiles_column])


def stereoisomers(name: str, path: Path, smiles_column: str, target: str, unit: str) -> dict:
    """Molecules that differ only in stereochemistry. An upper bound."""
    stereo_free = grouped(path, smiles_column, target, stereo=False)
    exact = grouped(path, smiles_column, target, stereo=True)
    repeats = [
        [float(v) for v in g]
        for identity, g in stereo_free.items()
        if len(g) > 1 and len(exact.get(identity, [])) != len(g)
    ]
    return numeric_record(
        name,
        unit,
        "stereoisomers",
        repeats,
        "molecules identical once stereochemistry is removed. NOT a replicate: a model that "
        "reads chiral tags can separate them and a chiral assay can genuinely tell them apart, "
        "so this is an upper bound on the label noise",
    )


# --------------------------------------------------------------------------
# PTP1B, from the records the labels were built from


def ptp1b_repeats() -> dict | None:
    if not NPASS.exists():
        return None
    benchmark = pd.read_csv(DATA_PROCESSED / "np_tasks" / "ptp1b.csv")["pic50"]
    ceiling, floor_label = float(benchmark.max()), float(benchmark.min())

    kept: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with NPASS.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            # The benchmark's own filter: configs/tasks/ptp1b.yaml.
            if row["target_id"] != PTP1B_TARGET or row["activity_type"] != "IC50":
                continue
            if row["activity_relation"] != "=" or row["activity_units"] != "nM":
                continue
            try:
                value = float(row["activity_value"])
            except ValueError:
                continue
            if value > 0:
                kept[row["np_id"]][row["ref_id"]].append(9 - math.log10(value))

    groups, dropped = [], 0
    for records_by_paper in kept.values():
        # One value per publication first. Several rows from one paper are one
        # experiment written down more than once, and counting them as repeats
        # both inflates the evidence and pulls the spread down.
        per_paper = [statistics.median(v) for v in records_by_paper.values()]
        if len(per_paper) < 2:
            continue
        # The benchmark drops three compounds annotated to this target that
        # inhibit a different enzyme, and they are the whole top of the potency
        # range. Their np_ids are not recoverable from this file, so compounds
        # outside the labels the benchmark actually carries are left out here
        # too rather than being measured as if the benchmark held them.
        if statistics.median(per_paper) > ceiling or statistics.median(per_paper) < floor_label:
            dropped += 1
            continue
        groups.append(per_paper)

    record = numeric_record(
        "PTP1B inhibition",
        "potency units (pIC50)",
        "repeat measurements",
        groups,
        "the same compound assayed against PTP1B in different publications, read from the NPASS "
        "records the benchmark's labels were built from, under the benchmark's own filter: "
        "IC50 only, uncensored only, nanomolar only, one value per publication",
    )
    record["compounds_outside_the_benchmark_label_range"] = dropped
    return record


# --------------------------------------------------------------------------
# vapour pressure: there is no repeat to measure


def vapour_repeats() -> dict | None:
    """Why this benchmark gets no line, rather than a line from the wrong file.

    A first attempt measured VP_2.9_update.csv, the other vapour-pressure
    member of the OPERA archive. That is the wrong set: it holds the chemicals
    OPERA added after the modelling set was frozen, and it shares 7 structures
    with the 2,815 of VP_QR.sdf that the benchmark is built from, none of them
    among the ones it repeats. Its repeats were also mostly one value entered
    twice. A number from it is not this benchmark's label noise.

    VP_QR.sdf itself carries one record per structure, so the benchmark offers
    no replicate at all. That is the finding, and the figure says so instead of
    drawing a line.
    """
    if not OPERA.exists():
        return None
    structures: set[str] = set()
    repeated = 0
    with zipfile.ZipFile(OPERA) as archive:
        name = next(n for n in archive.namelist() if n.endswith("VP_QR.sdf"))
        with archive.open(name) as binary:
            pending = None
            for raw in io.TextIOWrapper(binary, encoding="utf-8", errors="replace"):
                line = raw.rstrip("\n").rstrip("\r")
                if line.startswith("> <") and line.endswith(">"):
                    pending = line[3:-1]
                    continue
                if pending == "Canonical_QSARr" and line.strip():
                    repeated += line.strip() in structures
                    structures.add(line.strip())
                pending = None
    return {
        "benchmark": "Vapour pressure",
        "unit": "log10 mmHg",
        "kind": "no replicate",
        "measure": "none",
        "molecules": 0,
        "informative": 0,
        "records": len(structures),
        "value": float("nan"),
        "low": float("nan"),
        "high": float("nan"),
        "structures_repeated_in_the_source": repeated,
        "note": "the benchmark's source file holds one record per structure, so it carries no "
        "repeat measurement and no label noise can be measured from it; the archive's other "
        "vapour-pressure file is a different set of chemicals and was not used",
    }


# --------------------------------------------------------------------------
# biological origin, from COCONUT's own organism lists

KINGDOMS = {
    "plants": "plants",
    "plant": "plants",
    "fungi": "fungi",
    "fungus": "fungi",
    "fungal": "fungi",
    "bacteria": "bacteria",
    "bacterium": "bacteria",
    "bacterial": "bacteria",
}
WORD = re.compile(r"[A-Za-z]+")


class _Chain(io.RawIOBase):
    """The byte-parts of one gzip stream, read back as that stream."""

    def __init__(self, handles):
        self._handles, self._index = handles, 0

    def readable(self) -> bool:
        return True

    def readinto(self, target):
        while self._index < len(self._handles):
            read = self._handles[self._index].readinto(target)
            if read:
                return read
            self._index += 1
        return 0


def origin_contested() -> dict | None:
    parts = sorted(COCONUT_DB.glob("COCONUT_DB.sdf.gz.part-*"))
    if not parts or not ORIGIN_SOURCES.exists():
        return None

    assigned: dict[str, str] = {}
    for kingdom in ("plants", "fungi", "bacteria"):
        with gzip.open(ORIGIN_SOURCES / f"{kingdom}.csv.gz", "rt") as handle:
            for row in csv.DictReader(handle):
                assigned[row["coconut_id"]] = kingdom

    named: dict[str, set[str]] = {}
    chain = io.BufferedReader(_Chain([p.open("rb") for p in parts]))
    text = io.TextIOWrapper(gzip.GzipFile(fileobj=chain), encoding="utf-8", errors="replace")
    identifier = taxa = pending = None
    try:
        for raw in text:
            line = raw.rstrip("\n").rstrip("\r")
            if line.startswith("> <") and line.endswith(">"):
                pending = line[3:-1]
                continue
            if line == "$$$$":
                if identifier in assigned and taxa is not None:
                    words = {w.lower() for w in WORD.findall(taxa)}
                    named[identifier] = {KINGDOMS[w] for w in words if w in KINGDOMS}
                identifier = taxa = pending = None
                continue
            if pending == "coconut_id":
                identifier = line.strip()
            elif pending == "textTaxa":
                taxa = line
            pending = None
    except (EOFError, gzip.BadGzipFile, zlib.error) as problem:
        # A truncated download reads as a broken stream. Say so rather than
        # reporting a share computed from the part that happened to arrive.
        print(f"  biological origin skipped: {COCONUT_DB} is incomplete ({problem})")
        return None

    with_a_kingdom = {k: v for k, v in named.items() if v}
    multi = {k: v for k, v in with_a_kingdom.items() if len(v) > 1}
    record = share_record(
        "Biological origin",
        "contested label",
        len(multi),
        len(with_a_kingdom),
        "of the benchmark's molecules that COCONUT annotates with any kingdom, the share it "
        "reports from more than one, so the benchmark's priority rule had to choose a single "
        "origin; molecules COCONUT leaves untaxonomised cannot be checked this way",
    )
    record["matched_in_coconut"] = len(named)
    record["benchmark_molecules"] = len(assigned)
    record["pairs"] = Counter(" and ".join(sorted(v)) for v in multi.values()).most_common()
    return record


# --------------------------------------------------------------------------


def main() -> None:
    records = []
    esol = DATA_RAW / "tasks" / "esol.csv"
    bbbp = DATA_RAW / "tasks" / "bbbp.csv"
    lipo = DATA_RAW / "candidates" / "lipophilicity.csv"
    ptp1b = DATA_PROCESSED / "np_tasks" / "ptp1b.csv"

    records.append(
        duplicate_rows(
            "ESOL", esol, "smiles", "measured log solubility in mols per litre", "log(mol/L)"
        )
    )
    records.append(stereoisomers("Lipophilicity", lipo, "smiles", "exp", "logD"))
    for record in (ptp1b_repeats(), vapour_repeats(), origin_contested()):
        if record is not None:
            records.append(record)
    records.append(contested_class("BBBP", bbbp, "smiles", "p_np"))
    # The stereoisomer bound for PTP1B, for the record: its labels are already
    # one per structure, so this is the only within-file check it allows.
    records.append(stereoisomers("PTP1B inhibition", ptp1b, "smiles", "pic50", "potency units"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2) + "\n")
    print(f"wrote {OUT}")
    for record in records:
        interval = f"[{record['low']:.3f}, {record['high']:.3f}]"
        print(
            f"  {record['benchmark']:<18} {record['kind']:<20} "
            f"{record['value']:.3f} {interval:<18} "
            f"n={record['molecules']:<6} {record['unit']}"
        )


if __name__ == "__main__":
    main()
