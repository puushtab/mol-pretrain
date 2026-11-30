#!/bin/bash
# The audit of 30 November, GPU half. Sensitivity arms and missing controls.
#   sbatch slurm/audit-sensitivity.sbatch recipe
#   sbatch slurm/audit-sensitivity.sbatch seeds
#
# None of these replaces a protocol arm. Each writes under its own arm name or
# its own directory and is reported beside the protocol numbers.
#
# recipe   Is the early-stopping rule what holds the baselines back?
#          chemprop and chemprop + descriptors trained for a fixed 50 epochs
#          with no early stopping (chemprop's published default), then the same
#          for the large untrained network and one pretrained one. And the
#          control the team report called missing: the large untrained network
#          GIVEN the descriptors, which separates "has the descriptors" from
#          "is small".
# seeds    How much of a score is training luck? Three training seeds on one
#          split, for the untrained network, one pretrained network and the
#          descriptor baseline. Written to runs/finetune_seeds so that no
#          existing table can pool them with the campaign.
#
# Finished cells are skipped, so a timeout can be resubmitted unchanged.
#SBATCH -J nc-audit
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/slurm
export UV_CACHE_DIR="$HOME/.cache/uv"
export NC_DATA_DIR="${NC_DATA_DIR:-$HOME/orcd/scratch/natural-compounds-data}"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-train"
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
PHASE="${1:?give a phase: recipe or seeds}"
PRETRAINED="runs/pretrain/pubchem_noleak_n25000_s0/best.pt"
ORIGIN="np_origin_plant np_origin_fungal np_origin_bacterial"

out_for() {
    case "$1" in
        np_origin_*) echo runs/finetune_a19 ;;
        vapor_pressure_clustered) echo runs/finetune_vp_clustered ;;
        *) echo runs/finetune_bench ;;
    esac
}

ft() {  # ft <task> <init> [extra flags]
    local task="$1" init="$2"; shift 2
    echo "== $(date '+%H:%M:%S') $task init=$init $*"
    "$PY" scripts/finetune.py "configs/tasks/$task.yaml" --init "$init" \
        --out "${OUT:-$(out_for "$task")}" "$@"
}

"$PY" scripts/check_checkpoints.py > /dev/null
case "$PHASE" in
recipe)
    # A fixed-epoch cell is not a protocol cell, and evaluate.py refuses a
    # directory that mixes the two. They get a directory of their own.
    for task in $ORIGIN ptp1b vapor_pressure vapor_pressure_clustered; do
        OUT=runs/finetune_fixed50 ft "$task" chemprop --fixed-epochs 50
        OUT=runs/finetune_fixed50 ft "$task" chemprop --descriptors --fixed-epochs 50
    done
    for task in $ORIGIN ptp1b vapor_pressure vapor_pressure_clustered; do
        ft "$task" scratch --descriptors
    done
    # The large networks last: they are the slow ones, and one origin task is
    # enough to see whether the stopping rule hides part of what pretraining gives.
    for task in np_origin_plant ptp1b vapor_pressure_clustered; do
        OUT=runs/finetune_fixed50 ft "$task" scratch --fixed-epochs 50
        OUT=runs/finetune_fixed50 ft "$task" "$PRETRAINED" --fixed-epochs 50
    done
    ;;
seeds)
    OUT=runs/finetune_seeds
    for task in np_origin_plant ptp1b vapor_pressure_clustered; do
        ft "$task" chemprop --descriptors --train-seed 0 --train-seed 1 --train-seed 2
        ft "$task" scratch --train-seed 0 --train-seed 1 --train-seed 2
        ft "$task" "$PRETRAINED" --train-seed 0 --train-seed 1 --train-seed 2
    done
    ;;
*) echo "unknown phase $PHASE" >&2; exit 1 ;;
esac
echo "== $(date '+%H:%M:%S') done"
