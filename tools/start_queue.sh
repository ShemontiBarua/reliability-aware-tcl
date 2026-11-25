#!/usr/bin/env bash
# [AML project] Start a run queue inside a detached tmux session (survives disconnects).
# Usage: tools/start_queue.sh <queue_name> <gpu ids...> -- <config.yml ...>
# Watch: tmux ls ; tail -f ../logs/queue_<queue_name>.txt ; tmux attach -t queue_<queue_name>
set -euo pipefail
NAME=$1; shift
GPUS=()
while [ "$1" != "--" ]; do GPUS+=("$1"); shift; done
shift
DIR=$(cd "$(dirname "$0")/.." && pwd)
CFGS=()
for c in "$@"; do CFGS+=("$(realpath "$c")"); done
mkdir -p "$DIR/../logs"
tmux new-session -d -s "queue_$NAME" \
  "source ~/miniconda3/etc/profile.d/conda.sh && conda activate tcl_env && export PYTHONNOUSERSITE=1 && \
   cd $DIR && python tools/run_queue.py --name $NAME --gpus ${GPUS[*]} --configs ${CFGS[*]} 2>&1 | tee -a $DIR/../logs/queue_${NAME}_console.txt"
echo "started tmux session 'queue_$NAME' (GPUs ${GPUS[*]}, ${#CFGS[@]} configs)"
