#!/usr/bin/env bash
# [AML project] Launch one run on one GPU.
# Usage: tools/launch.sh <gpu_id> <config.yml> [nproc=1]
# Check `nvidia-smi` first: the machine is shared.
set -euo pipefail
GPU=$1; CFG=$2; NPROC=${3:-1}
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate tcl_env
export PYTHONNOUSERSITE=1
RUN=$(basename "$CFG" .yml)
PORT=$(( 20000 + $(echo -n "$RUN" | cksum | cut -d' ' -f1) % 20000 ))
mkdir -p ../logs
echo "run=$RUN gpu=$GPU port=$PORT nproc=$NPROC"
CUDA_VISIBLE_DEVICES=$GPU torchrun --master_port $PORT --nproc_per_node $NPROC main.py "$CFG" \
    > "../logs/${RUN}.log" 2>&1
