#!/usr/bin/env bash
# [AML project] Run one 3-epoch demo for the code videos and print ONE clear line per epoch.
# Usage (activate the conda env first):
#     bash configs/demo/run_demo.sh <gpu id> configs/demo/demo_temporal.yml
#     DATA_DIR=/path/to/cifar bash configs/demo/run_demo.sh 0 configs/demo/demo_temporal.yml
# DATA_DIR = folder that contains cifar-10-batches-py/ (default: ./data inside the repo).
# The conda env (default name tcl_env, or set TCL_ENV) is activated automatically if not active.
# All other paths are relative to the repo root: labels/ (in the repo), runs/demo/ and logs/demo/ (created).
# The full training log goes to logs/demo/<run>.log; the terminal only shows the per-epoch summary,
# read from the run's history.jsonl (written by the real, unchanged training code).
# On a shared machine, check `nvidia-smi` first and pick a free GPU.
set -euo pipefail
GPU=$1; CFG=$(readlink -f "$2")
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)     # repo root
OUT="$ROOT/runs/demo"
LOGDIR="$ROOT/logs/demo"
PY=${PYTHON:-python}
DATA_DIR=${DATA_DIR:-./data}
NAME=$(basename "$CFG" .yml)
WARMUP=$(grep -E "^warmup_epochs:" "$CFG" | awk '{print $2}')
EPOCHS=$(grep -E "^epochs:" "$CFG" | awk '{print $2}')
cd "$ROOT"
# activate the conda env (name: TCL_ENV, default tcl_env) unless it is already active
ENV_NAME=${TCL_ENV:-tcl_env}
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  set +u
  for base in "$(conda info --base 2>/dev/null || true)" "$HOME/miniconda3" "$HOME/anaconda3"; do
    if [ -n "$base" ] && [ -f "$base/etc/profile.d/conda.sh" ]; then
      source "$base/etc/profile.d/conda.sh"
      conda activate "$ENV_NAME" 2>/dev/null && break
    fi
  done
  set -u
fi
[ "${CONDA_DEFAULT_ENV:-}" = "$ENV_NAME" ] || echo "Warning: conda env '$ENV_NAME' not found; using the current python/torchrun"
export PYTHONNOUSERSITE=1
command -v torchrun >/dev/null || { echo "torchrun not found: activate the conda env first (see README.md)"; exit 1; }
[ -d "$DATA_DIR/cifar-10-batches-py" ] || { echo "CIFAR-10 not found in $DATA_DIR (set DATA_DIR, see README.md)"; exit 1; }
# use DATA_DIR: run a copy of the config with only data_folder replaced (same file name -> same run name)
TMPCFG="$(mktemp -d)/$NAME.yml"
sed "s#^data_folder:.*#data_folder: $DATA_DIR#" "$CFG" > "$TMPCFG"
mkdir -p "$OUT" "$LOGDIR"
LOG="$LOGDIR/${NAME}_$(date +%Y%m%d_%H%M%S).log"
PORT=$(( 20000 + $(echo -n "$NAME$$" | cksum | cut -d' ' -f1) % 20000 ))
echo "Demo: $NAME   config: $CFG   data: $DATA_DIR   GPU $GPU"
echo "Full training log: $LOG"
echo "Training $EPOCHS epochs; epochs 1..$((WARMUP-1)) = warm-up (original TCL), method ON from epoch $WARMUP. About 1 minute per epoch..."
BEFORE=$(ls -d "$OUT"/*-"$NAME" 2>/dev/null || true)
CUDA_VISIBLE_DEVICES=$GPU torchrun --master_port $PORT --nproc_per_node 1 main.py "$TMPCFG" > "$LOG" 2>&1 &
PID=$!

# find this run's folder (main.py names it <timestamp>-<config name>)
RUN=""
while [ -z "$RUN" ] && kill -0 $PID 2>/dev/null; do
  sleep 2
  for d in "$OUT"/*-"$NAME"; do
    [ -d "$d" ] && ! grep -qxF "$d" <<<"$BEFORE" && RUN=$d
  done
done

STATE=$(mktemp); echo 0 > "$STATE"
show_new_epochs() {
  [ -n "$RUN" ] && [ -f "$RUN/history.jsonl" ] || return 0
  "$PY" -I -c '
import json, sys
path, state, W, E = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
shown = int(open(state).read())            # training epochs already printed
rows = {r["epoch"]: r for r in (json.loads(l) for l in open(path) if l.strip())}
# history row k = state after k finished epochs (row 0 = before training). Its w_i is used in epoch k+1.
e = shown + 1
while e in rows and (e - 1) in rows:
    now, used = rows[e], rows[e - 1]         # used = refresh whose w_i was used while training epoch e
    on = e >= W                              # TCL rule (tcl.py, TCL.train): epoch e is warm-up if e < warmup_epochs
    if "temporal_active" in now:
        msg = ("TEMPORAL SMOOTHING ON (beta 0.5): w = 0.5*w_old + 0.5*w_raw | mean |w_smoothed - w_raw| = %.4f"
               % used["temporal_mean_abs_smoothed_minus_raw"]) if on else "TEMPORAL SMOOTHING OFF (warm-up: original TCL)"
    elif "neg_active" in now:
        msg = ("WEIGHTED NEGATIVES ON (tau 0.8, r 0.5): confident images %.1f%% (90th pct confidence %.2f) | negative pairs down-weighted %.2f%%"
               % (100 * now["neg_frac_confident_images"], now["neg_conf_p90"], 100 * now["neg_frac_downweighted"])) \
              if now.get("neg_active") == 1 else "WEIGHTED NEGATIVES OFF (warm-up: original TCL)"
    elif used.get("dual_variant"):
        msg = ("DUAL-SIGNAL v2 ON (variant %s): w = w1 * w2 | mean w1 %.3f, mean w2 %.3f, mean w %.3f | GMM fits %d, fallbacks %d"
               % (used["dual_variant"], used["dual_mean_w1"], used["dual_mean_w2"], used["mean_w"],
                  used["dual_num_fits"], used["dual_num_fallbacks"])) if on else "DUAL-SIGNAL v2 OFF (warm-up: original TCL)"
    else:
        msg = "METHOD OFF (warm-up: original TCL)"
    print("[epoch %d/%d] %s | noisy val acc %.2f%%" % (e, E, msg, 100 * now["val_acc_noisy"]), flush=True)
    shown = e; e += 1
open(state, "w").write(str(shown))
' "$RUN/history.jsonl" "$STATE" "$WARMUP" "$EPOCHS"
}
while kill -0 $PID 2>/dev/null; do show_new_epochs; sleep 5; done
set +e; wait $PID; RC=$?; set -e
show_new_epochs
if [ $RC -eq 0 ] && [ -n "$RUN" ] && [ -f "$RUN/results.json" ]; then
  echo "Demo finished OK. Run folder: $RUN"
  grep -o "FINAL.*" "$LOG" | tail -1
else
  echo "Demo FAILED (exit code $RC). See $LOG"; exit 1
fi
