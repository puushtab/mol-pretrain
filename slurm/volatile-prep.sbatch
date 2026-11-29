#!/bin/bash
# CPU preparation for the volatile-oriented corpora (28 November 2026): the
# Pyrfume odorant list and the volatile-like slice of PubChem. Submit from the
# repo root, in this order:
#
#   sbatch slurm/volatile-prep.sbatch caches
#       Pyrfume cache; stereochemistry-free keys of the pyrfume and pubchem
#       caches (the vapour-pressure exclusion matches on them); whole-molecule
#       properties of both caches (the volatile-like filter reads them).
#
#   then, on the login node, a few seconds each, once the pool sizes are known:
#   .venv/bin/python scripts/prepare_corpus.py configs/corpora/<corpus>.yaml \
#       --size N --seed 0 --task vapor_pressure --exclude-benchmarks --identity connectivity
#
#   sbatch --requeue slurm/volatile-prep.sbatch descriptors <run_id>
#       Mordred for one draw, in 10,000-molecule shards, standardised against
#       the frozen Stage C reference like every other arm. Finished shards are
#       skipped, so a requeued job carries on where it stopped.
#
# Every Python step here is a FILE, never a heredoc: these scripts use
# multiprocessing, and a worker spawned from a script on stdin dies and holds
# the job in RUNNING until walltime (see slurm/new-benchmarks-prep.sbatch).
#SBATCH -J nc-vol-prep
#SBATCH -p mit_normal,mit_preemptable
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -o runs/slurm/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/slurm
export NC_DATA_DIR="$HOME/orcd/scratch/natural-compounds-data"

STAGE="${1:?give a stage: caches, or descriptors <run_id>}"
PY=".venv/bin/python"
REFERENCE="pubchem_n100000_s0"
CORPORA="$NC_DATA_DIR/processed/corpora"
DESC="$NC_DATA_DIR/processed/descriptors"
NPROC="${SLURM_CPUS_PER_TASK:-8}"

echo "== $(date '+%H:%M:%S') stage $STAGE, environment"
$PY -c "import mordred, rdkit, zarr, polars, natural_compounds; print('   imports ok')"

if [ "$STAGE" = "caches" ]; then
    echo "== $(date '+%H:%M:%S') the Pyrfume files are the pinned ones"
    $PY scripts/fetch_pyrfume.py --verify

    echo "== $(date '+%H:%M:%S') Pyrfume cache"
    $PY scripts/build_cache.py configs/corpora/pyrfume.yaml --workers 4

    echo "== $(date '+%H:%M:%S') stereochemistry-free keys"
    $PY scripts/connectivity_keys.py configs/corpora/pyrfume.yaml --nproc "$NPROC"
    $PY scripts/connectivity_keys.py configs/corpora/pubchem.yaml --nproc "$NPROC"

    echo "== $(date '+%H:%M:%S') whole-molecule properties"
    $PY scripts/molecule_properties.py configs/corpora/pyrfume.yaml --nproc "$NPROC"
    $PY scripts/molecule_properties.py configs/corpora/pubchem.yaml --nproc "$NPROC"

elif [ "$STAGE" = "descriptors" ]; then
    RUN="${2:?give the run id of the draw, for example pyrfume_noleakskel_n9000_s0}"
    CSV="$CORPORA/$RUN.csv"
    test -f "$CSV"
    test -f "$DESC/${REFERENCE}_feature_means.npy"
    # The draw must hold no vapour-pressure benchmark molecule. prepare_corpus.py
    # already refuses to write one that does; checked again because the stats
    # file is what the write-up will quote.
    grep -q '"sample_benchmark_overlap": 0' "$CORPORA/$RUN.stats.json"
    grep -q '"benchmark_identity": "connectivity"' "$CORPORA/$RUN.stats.json"

    size=$(( $(wc -l < "$CSV") - 1 ))
    shards=$(( (size + 9999) / 10000 ))
    echo "== $(date '+%H:%M:%S') describe $RUN: $size molecules, $shards shard(s)"
    for ((i = 0; i < shards; i++)); do
        $PY scripts/compute_descriptors.py "$CSV" --shard "$i" --n-shards "$shards" --nproc "$NPROC"
    done

    echo "== $(date '+%H:%M:%S') standardise $RUN against $REFERENCE"
    $PY scripts/compute_descriptors.py "$CSV" --finalize --reference "$REFERENCE"

    # The frozen objective: the vectors must be the reference's own, byte for byte.
    cmp "$DESC/${RUN}_feature_means.npy" "$DESC/${REFERENCE}_feature_means.npy"
    cmp "$DESC/${RUN}_feature_vars.npy" "$DESC/${REFERENCE}_feature_vars.npy"
else
    echo "unknown stage $STAGE" >&2
    exit 1
fi
echo "== $(date '+%H:%M:%S') done"
