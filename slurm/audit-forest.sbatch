#!/bin/bash
# The audit of 30 November, CPU half: the fingerprint baseline everywhere.
#   sbatch slurm/audit-forest.sbatch
#
# Two things the team report of 28 November listed as not done.
#
# 1. The forest on PTP1B and on vapour pressure (both split families). It had
#    run on biological origin only, so "does a conventional method keep up?"
#    had an answer on one benchmark out of three.
# 2. forest_trainonly on every benchmark: the same forest fitted on the drawn
#    training labels alone. The protocol forest also sees the validation
#    labels, about twelve percent more than a neural arm spends on its weights,
#    and this arm measures how much of its lead that buys.
#
# Finished cells are skipped, so a resubmission is free.
#SBATCH -J nc-audit-forest
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/slurm
export NC_DATA_DIR="${NC_DATA_DIR:-$HOME/orcd/scratch/natural-compounds-data}"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-train"
PY="$UV_PROJECT_ENVIRONMENT/bin/python"

run() {  # run <out> <task> [extra flags]
    local out="$1" task="$2"; shift 2
    echo "== $(date '+%H:%M:%S') forest $task -> $out $*"
    "$PY" scripts/baseline_forest.py "configs/tasks/$task.yaml" --out "$out" "$@"
}

run runs/finetune_bench ptp1b
run runs/finetune_bench vapor_pressure
run runs/finetune_vp_clustered vapor_pressure_clustered
run runs/finetune_bench ptp1b --train-only
run runs/finetune_bench vapor_pressure --train-only
run runs/finetune_vp_clustered vapor_pressure_clustered --train-only
for task in np_origin_plant np_origin_fungal np_origin_bacterial; do
    run runs/finetune_a19 "$task" --train-only
done
echo "== $(date '+%H:%M:%S') done"
