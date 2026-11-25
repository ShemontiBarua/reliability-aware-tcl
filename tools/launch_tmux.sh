#!/usr/bin/env bash
# [AML project] Start one run inside a detached tmux session, so it survives SSH/VS Code disconnects.
# Usage: tools/launch_tmux.sh <gpu_id> <config.yml>
# Watch:  tmux ls ; tmux attach -t <run_name> ; tail -f ../logs/<run_name>.log
set -euo pipefail
GPU=$1; CFG=$(realpath "$2")
DIR=$(cd "$(dirname "$0")/.." && pwd)
RUN=$(basename "$CFG" .yml)
tmux new-session -d -s "$RUN" "bash $DIR/tools/launch.sh $GPU $CFG; echo EXIT_CODE=\$? >> $DIR/../logs/${RUN}.log"
echo "started tmux session '$RUN' on GPU $GPU"
