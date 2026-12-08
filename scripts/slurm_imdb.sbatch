#!/bin/bash
# IMDB + GRU sweep on a SLURM cluster (same layout as slurm_pilot.sbatch, for configs/imdb_gru.yaml).
# T in {0.5, 1, 2}, seeds 0-2, LR conditions fixed + compensated  ->  3 x 3 x 2 = 18 runs, one per array task.
# Note: IMDB uses AdamW, for which lr_mode=compensated currently uses the same LR as fixed.
#
# One-time setup on the LOGIN node (compute nodes may have no internet). This caches the
# Hugging Face IMDB and Yelp (shift set) datasets under ./data, where the loader looks for them:
#   python -c "from datasets import load_dataset as L; L('stanfordnlp/imdb', cache_dir='./data'); L('fancyzhx/yelp_polarity', split='test', cache_dir='./data')"
#   mkdir -p logs
#
# Submit (from the repo root):
#   sbatch scripts/slurm_imdb.sbatch
# Re-submitting is safe: finished runs are skipped.

#SBATCH --job-name=softmax-imdb
#SBATCH --array=0-17                # 18 shards; keep in sync with N_SHARDS below
#SBATCH --partition=gpul40q         # Cradle L40 GPU partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4           # matches train.num_workers: 4
#SBATCH --mem=16G
#SBATCH --time=03:00:00             # one 10-epoch GRU run per task
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
N_SHARDS=18

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
source .venv/bin/activate
export HF_DATASETS_OFFLINE=1        # use the dataset cached in ./data; don't contact the internet

echo "host=$(hostname) shard=${SLURM_ARRAY_TASK_ID}/${N_SHARDS} commit=$(git rev-parse --short HEAD)"
nvidia-smi -L || true

python scripts/run_sweep.py \
    --config configs/imdb_gru.yaml \
    --stage main \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" \
    --set 'sweep.temperatures=[0.5,1.0,2.0]' \
    --set 'sweep.seeds=[0,1,2]' \
    --set 'sweep.lr_modes=[fixed,compensated]' \
    --set 'sweep.logitnorm_taus=[]'
