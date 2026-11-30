#!/bin/bash
# Lipophilicity, the third Stage D benchmark, on every arm of the Stage D slide.
#   sbatch slurm/lipophilicity.sbatch references
#   sbatch slurm/lipophilicity.sbatch zinc
#   sbatch slurm/lipophilicity.sbatch coconut
#
# WHY A DIRECTORY OF ITS OWN. scripts/stage_d_composition.py checks that every
# arm under runs/finetune_stage_d holds EXACTLY the registered grid of task,
# label count and split. A third task in that directory fails the check and
# would stop the ESOL and BBBP figures from being drawn at all. So these cells
# land in runs/finetune_lipo and are read from there.
#
# The benchmark is 4,200 measured octanol/water coefficients at pH 7.4, with
# ten frozen scaffold splits of 3,360/420/420. The Stage D design uses five
# splits; all ten are run here because the task config registers ten and the
# extra cells cost little. Which of them a figure draws is a separate choice.
#
# One caveat belongs on any figure made from this: only 18 per cent of these
# molecules appear in the pretraining pool, against 73 per cent for BBBP and
# 93 per cent for ESOL, because they are AstraZeneca compounds deposited to
# ChEMBL after the released corpus was built. A null result here is the
# expected outcome, not an informative one. See configs/tasks/lipophilicity.yaml.
#
# Finished cells are skipped, so a timeout can be resubmitted unchanged.
#SBATCH -J nc-lipo
#SBATCH --gres=gpu:1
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
OUT=runs/finetune_lipo
TASK=configs/tasks/lipophilicity.yaml
PHASE="${1:?give a phase: references, zinc or coconut}"

ft() {  # ft <init> [extra flags]
    local init="$1"; shift
    echo "== $(date '+%H:%M:%S') init=$init $*"
    "$PY" scripts/finetune.py "$TASK" --init "$init" --out "$OUT" "$@"
}

"$PY" scripts/check_checkpoints.py > /dev/null
case "$PHASE" in
references)
    ft scratch
    ft chemprop --descriptors
    ft released
    ft runs/pretrain/pubchem_n25000_s0/best.pt
    ft runs/pretrain/pubchem_n25000_s1/best.pt
    ;;
zinc)
    for seed in 0 1 2; do ft "runs/pretrain/zinc_general_noleak_n25000_s${seed}/best.pt"; done
    for seed in 0 1 2; do ft "runs/pretrain/zinc_nplike_noleak_n25000_s${seed}/best.pt"; done
    ;;
coconut)
    for seed in 0 1 2; do ft "runs/pretrain/coconut_noleak_n25000_s${seed}/best.pt"; done
    ;;
*) echo "unknown phase $PHASE" >&2; exit 1 ;;
esac
echo "== $(date '+%H:%M:%S') done"
