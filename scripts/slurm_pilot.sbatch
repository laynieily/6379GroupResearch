#!/bin/bash
# Pilot sweep on a SLURM cluster: CIFAR-10 + ResNet-18, T in {0.5, 1, 2}, seeds 0-2,
# LR conditions fixed + compensated  ->  3 x 3 x 2 = 18 runs, split over 6 array tasks (3 runs each).
#
# CHECK --time after the first task finishes (3 h is a guess).
#
# One-time setup on the LOGIN node (compute nodes often have no internet):
#   cd <repo> && git checkout feat/research-design-analysis
#   (create the `softmax` conda env with Python 3.11 and `pip install -e ".[dev]"`; see the setup steps)
#   python -c "import torchvision; torchvision.datasets.CIFAR10('./data', download=True)"
#   mkdir -p logs
#
# Preview the run list without training:
#   python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main --dry-run \
#       --set 'sweep.temperatures=[0.5,1.0,2.0]' --set 'sweep.lr_modes=[fixed,compensated]' \
#       --set 'sweep.logitnorm_taus=[]'
#
# Submit (from the repo root):
#   sbatch scripts/slurm_pilot.sbatch
# Re-submitting is safe: finished runs are skipped.

#SBATCH --job-name=softmax-pilot
#SBATCH --array=0-5%2               # 6 shards, at most 2 running at once (be polite on shared GPUs); keep 0-5 in sync with N_SHARDS
#SBATCH --partition=gpul40q         # Cradle GPU partitions: gpul40q, kimq (may be restricted), gpua30q (down)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4           # matches train.num_workers: 4
#SBATCH --mem=16G
#SBATCH --time=03:00:00             # CHECK: ~3 runs per task; raise if your GPU is slow
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
N_SHARDS=6

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
# Python comes from a personal Miniconda env named `softmax` (system Python is 3.6, too old)
source "$HOME/miniconda3/bin/activate"
conda activate softmax

echo "host=$(hostname) shard=${SLURM_ARRAY_TASK_ID}/${N_SHARDS} commit=$(git rev-parse --short HEAD)"
nvidia-smi -L || true

python scripts/run_sweep.py \
    --config configs/cifar10_resnet.yaml \
    --stage main \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" \
    --set 'sweep.temperatures=[0.5,1.0,2.0]' \
    --set 'sweep.seeds=[0,1,2]' \
    --set 'sweep.lr_modes=[fixed,compensated]' \
    --set 'sweep.logitnorm_taus=[]'

# After ALL array tasks finish, summarise on the login node:
#   python scripts/aggregate.py --plot
#   python scripts/analyze.py --plot
