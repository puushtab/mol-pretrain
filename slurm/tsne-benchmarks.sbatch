#!/bin/bash
# The t-SNE behind docs/figures/tsne_esol_bbbp_lipo and tsne_ptp1b_vp_origin.
# Submit from the repo root:
#   sbatch slurm/tsne-benchmarks.sbatch
# then draw on the login node, which reads the cache this writes:
#   .venv/bin/python scripts/plot_tsne_benchmarks.py
#
# CPU only, a few minutes on eight cores. Three steps: the t-SNE of about
# 13,600 molecules; each shown benchmark molecule's most similar molecule in
# every whole 20,000-molecule library draw; and the connectivity keys of every
# library and benchmark row for the exposure table. Memory stays under a few GB:
# sklearn chunks its distances and tanimoto_matrix is one benchmark at a time. Preemptable is fine: a requeued run
# starts over and rewrites the same cache.
#SBATCH -J nc-tsne
#SBATCH -p mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o runs/slurm/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/slurm
export NC_DATA_DIR="$HOME/orcd/scratch/natural-compounds-data"

echo "== $(date '+%H:%M:%S') embedding"
.venv/bin/python scripts/plot_tsne_benchmarks.py --refresh --threads "$SLURM_CPUS_PER_TASK"
echo "== $(date '+%H:%M:%S') done"
