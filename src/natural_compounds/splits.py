"""Splits, generated once with a fixed seed and reused by every condition.

Three kinds, because the benchmarking work this project builds on found that the
kind of split changes which model wins. Scaffold is the field default, time is
harder and closer to real use, random is the easy control.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from natural_compounds.chem import murcko_scaffold

Split = tuple[list[int], list[int], list[int]]


def _subset_sizes(n: int, fractions: Sequence[float]) -> tuple[int, int]:
    if len(fractions) != 3 or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("fractions must be three numbers summing to 1")
    return int(fractions[0] * n), int(fractions[1] * n)


def scaffold_split(
    smiles: Sequence[str], fractions: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 0
) -> Split:
    """Split indices so that whole Murcko scaffolds stay within one subset.

    Follows Chemprop: groups bigger than half the test subset are placed first,
    the rest are shuffled, and each group goes to the first subset with room for
    it. Test takes whatever is left and can overshoot when a few groups are very
    large. Check realised_fractions on a task you have not split before.

    Rows RDKit cannot parse belong to no subset: no model can train on or be
    scored on them, and grouping them under a pseudo-scaffold would move them
    as a block into whichever subset had room. The returned indices therefore
    cover the parseable rows only.
    """
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        scaffold = murcko_scaffold(s)
        if scaffold is not None:
            groups[scaffold].append(i)
    n_valid = sum(len(g) for g in groups.values())
    n_train, n_val = _subset_sizes(n_valid, fractions)
    n_test = n_valid - n_train - n_val

    large = [g for g in groups.values() if len(g) > n_test / 2]
    small = [g for g in groups.values() if len(g) <= n_test / 2]
    rng = np.random.default_rng(seed)
    rng.shuffle(large)
    rng.shuffle(small)

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for group in large + small:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        elif len(val) + len(group) <= n_val:
            val.extend(group)
        else:
            test.extend(group)
    return train, val, test


def fingerprint_clusters(
    smiles: Sequence[str], indices: Sequence[int], cutoff: float = 0.6
) -> list[list[int]]:
    """Break one group of molecules into clusters of similar structures.

    Butina clustering on Morgan fingerprints: every molecule joins the first
    cluster whose centroid it resembles at least `cutoff`, and the clusters are
    found in order of how many neighbours each molecule has. Deterministic,
    given the same molecules in the same order.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    keep, prints = [], []
    for i in indices:
        mol = Chem.MolFromSmiles(smiles[i])
        if mol is not None:
            keep.append(i)
            prints.append(generator.GetFingerprint(mol))
    if not keep:
        return []
    # Butina wants the lower triangle of the distance matrix, row by row.
    distances: list[float] = []
    for row in range(1, len(prints)):
        similarity = DataStructs.BulkTanimotoSimilarity(prints[row], prints[:row])
        distances.extend(1 - value for value in similarity)
    clusters = Butina.ClusterData(distances, len(prints), 1 - cutoff, isDistData=True)
    return [[keep[member] for member in cluster] for cluster in clusters]


def scaffold_split_clustered(
    smiles: Sequence[str],
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    cutoff: float = 0.6,
) -> Split:
    """A scaffold split in which the oversized scaffold groups are broken up.

    `scaffold_split` keeps whole Murcko scaffolds together, which is what makes
    it a hard split. It has one failure mode: a scaffold that half the dataset
    shares cannot be divided, so it lands whole in training on every seed and
    is never tested. On vapour pressure the empty scaffold, which RDKit returns
    for every ring-free molecule, covers 1,120 of 2,368 molecules, and the
    single-benzene scaffold another 468; together they are 84 per cent of the
    training fold on all ten seeds and neither is ever tested. The ring-free
    molecules are also the volatile end of that benchmark.

    Here any group too big to fit in the test subset is broken into clusters of
    structurally similar molecules, and those clusters are placed like any other
    group. Molecules that resemble each other still stay on one side, so the
    split stays hard; what changes is that no single group can monopolise the
    training fold.

    This is a different recipe, not a better setting of the same one. It is
    opt-in per task through `split.type: scaffold_clustered`, so every split
    already frozen under `scaffold` is untouched.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, molecule in enumerate(smiles):
        scaffold = murcko_scaffold(molecule)
        if scaffold is not None:
            groups[scaffold].append(i)
    n_valid = sum(len(g) for g in groups.values())
    n_train, n_val = _subset_sizes(n_valid, fractions)
    n_test = n_valid - n_train - n_val

    parts: list[list[int]] = []
    for members in groups.values():
        if len(members) > n_test / 2:
            parts.extend(fingerprint_clusters(smiles, members, cutoff) or [members])
        else:
            parts.append(members)

    large = [g for g in parts if len(g) > n_test / 2]
    small = [g for g in parts if len(g) <= n_test / 2]
    rng = np.random.default_rng(seed)
    rng.shuffle(large)
    rng.shuffle(small)

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for group in large + small:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        elif len(val) + len(group) <= n_val:
            val.extend(group)
        else:
            test.extend(group)
    return train, val, test


def random_split(
    n_items: int, fractions: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 0
) -> Split:
    n_train, n_val = _subset_sizes(n_items, fractions)
    order = np.random.default_rng(seed).permutation(n_items).tolist()
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def time_split(dates: Sequence[Any], fractions: Sequence[float] = (0.8, 0.1, 0.1)) -> Split:
    """Oldest molecules train, newest test.

    Molecules with no date go to test rather than train, since treating an
    unknown date as old would move the easy case into training.
    """
    n_train, n_val = _subset_sizes(len(dates), fractions)
    known = [i for i, d in enumerate(dates) if d is not None and d == d]
    unknown = [i for i, d in enumerate(dates) if d is None or d != d]
    order = sorted(known, key=lambda i: dates[i]) + unknown
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def make_split(
    smiles: Sequence[str],
    split_cfg: dict[str, Any],
    seed: int = 0,
    dates: Sequence[Any] | None = None,
) -> Split:
    kind = split_cfg.get("type", "scaffold")
    fractions = split_cfg.get("fractions", (0.8, 0.1, 0.1))
    if kind == "scaffold":
        return scaffold_split(smiles, fractions, seed)
    if kind == "scaffold_clustered":
        return scaffold_split_clustered(
            smiles, fractions, seed, split_cfg.get("cluster_cutoff", 0.6)
        )
    if kind == "random":
        return random_split(len(smiles), fractions, seed)
    if kind == "time":
        if dates is None:
            raise ValueError("a time split needs a date column; set date_column in the task config")
        return time_split(dates, fractions)
    raise ValueError(f"unknown split type {kind!r}")


def realised_fractions(split: Split) -> tuple[float, float, float]:
    sizes = [len(subset) for subset in split]
    total = sum(sizes)
    return sizes[0] / total, sizes[1] / total, sizes[2] / total


def label_budget(
    train: list[int],
    val: list[int],
    count: int | None,
    seed: int,
    classes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The labelled molecules this cell may use, drawn with the split seed.

    The count is the training budget and validation shrinks with it. A cell that
    trains on 50 labels and validates on 203 has consumed 253, so its early
    stopping is far better informed than the regime it claims to represent. Two
    is the floor, because a single validation molecule stops nothing.

    `classes` is the label of every row of the task, indexed by row, and is
    passed for classification only (docs/protocol.md, Amendment 16). A
    validation draw that holds one class cannot stop anything either: its loss
    rewards confidence and nothing else. When the drawn prefix is one class its
    last slot goes to the first later molecule of the same permutation that
    carries the other class. The draw keeps its size, so the budget still counts
    what Amendment 3 says it counts, and no new random number is drawn, so every
    other draw is exactly what it was. If no later molecule differs the prefix
    comes back as it is and the caller decides what a one-class cell means.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx = np.asarray(train), np.asarray(val)
    # One permutation per split, and every budget is a prefix of it. So the 50
    # drawn molecules are the first 50 of the 100, which are the first 100 of
    # the 500. Drawing each budget afresh would change which molecules as well
    # as how many between adjacent points, and the low-label curve is where the
    # effect is supposed to live. Stage C nests its corpus sizes for the same
    # reason.
    order, val_order = rng.permutation(train_idx), rng.permutation(val_idx)
    if count is None or count >= len(order):
        return order, val_order
    keep = min(len(val_order), max(2, round(count * len(val_order) / len(order))))
    drawn_val = val_order[:keep]
    if classes is not None:
        labels = np.asarray(classes)
        if len(np.unique(labels[drawn_val])) == 1:
            later = val_order[keep:]
            other = later[labels[later] != labels[drawn_val[0]]]
            if len(other):
                drawn_val = np.append(drawn_val[:-1], other[0])
    return order[:count], drawn_val


def splits_fingerprint(directory: Path) -> str | None:
    """A digest over the frozen split files themselves.

    This is the one thing every arm has to share. The splits live under
    DATA_PROCESSED, which NC_DATA_DIR moves onto scratch on the cluster, so a
    machine that does not have them generates its own from whatever is checked
    out there. Two arms on two machines would then be scored on different test
    molecules while every table still printed a confident paired interval.

    Hashing the files rather than the inputs that made them catches that
    whatever the cause, a different RDKit, a different commit or a stray rerun.
    """
    files = sorted(directory.glob("seed*.json"))
    if not files:
        return None
    running = hashlib.sha256()
    for path in files:
        running.update(path.name.encode())
        running.update(path.read_bytes())
    return running.hexdigest()[:16]


def split_file_digest(directory: Path, seed: int) -> str | None:
    """A digest over the one split file a cell actually read.

    `splits_fingerprint` hashes every `seed*.json` in the directory, which is
    the right check when the campaign is closed and the wrong one the moment it
    is extended. Adding a sixth seed changes the directory digest for all five
    that came before, and evaluate.py then refuses to pool a finished cell with
    a new one although neither was scored on a molecule the other did not see.

    This is the per-cell version. Two cells carrying the same value were scored
    on the same test rows, whatever else has since landed in the directory.
    Both digests are recorded, so nothing that relied on the old one breaks.
    """
    path = directory / f"seed{seed}.json"
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def splits_provenance(directory: Path, source_digest: str, sizes: dict) -> dict:
    """What produced these splits, written beside them."""
    from natural_compounds.manifest import build_manifest_fields

    record = build_manifest_fields(
        step="make_splits", source_sha256=source_digest, realised_sizes=sizes
    )
    (directory / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
