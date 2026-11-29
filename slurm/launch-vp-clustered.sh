#!/bin/bash
# Re-run every arm on the repaired vapour-pressure splits (configs/tasks/
# vapor_pressure_clustered.yaml). One job per arm, 40 cells each, about three
# minutes of GPU time. Run once from the repo root:
#
#   bash slurm/launch-vp-clustered.sh
#
# Results go to runs/finetune_vp_clustered/, a directory of their own, so the
# frozen vapour_pressure results stay exactly as they are and the two can be
# read side by side. Finished cells are skipped, so a requeued or resubmitted
# job carries on where it stopped.
#
# Spread across GPU types because the site plugin defaults a generic request to
# l40s, which queues every job behind one model of card.
set -euo pipefail
cd "$(dirname "$0")/.."
export NC_DATA_DIR="$HOME/orcd/scratch/natural-compounds-data"
OUT="runs/finetune_vp_clustered"
TASK="configs/tasks/vapor_pressure_clustered.yaml"
JOBS="runs/slurm/vp-clustered-jobs.txt"
mkdir -p runs/slurm "$OUT"

test -f "$NC_DATA_DIR/processed/splits/vapor_pressure_clustered/seed9.json" || {
    echo "the repaired splits are not frozen; run make_splits.py first" >&2; exit 1; }

ARMS=$(.venv/bin/python -c "
import polars as pl
print(' '.join(sorted(pl.read_csv('runs/finetune_bench/results_per_run.csv', infer_schema_length=100000)['arm'].unique().to_list())))")

GPUS=(a100 h100 h200 l40s); i=0
for arm in $ARMS; do
    case "$arm" in
        chemprop|chemprop_descriptors|scratch|released) init="$arm" ;;
        *) init="runs/pretrain/$arm/best.pt"
           test -f "$init" || { echo "missing $init" >&2; exit 1; } ;;
    esac
    gpu=${GPUS[$((i % 4))]}; i=$((i + 1))
    id=$(sbatch --parsable --requeue -p mit_preemptable --gres=gpu:"$gpu":1 --time=02:00:00 \
        -J "nc-ft-vpc-$arm" slurm/finetune-tasks.sbatch "$init" "$OUT" "$TASK")
    echo "$arm $id ($gpu)" | tee -a "$JOBS"
done
echo "submitted $i jobs"
