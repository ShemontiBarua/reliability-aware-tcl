# CS 8267 project — shared TCL code base

Upstream: https://github.com/Hzzone/TCL, frozen at commit `86fc890` (branch `shared-baseline`).
Environment: conda env `tcl_env` (Python 3.10, torch 2.1.2 + CUDA 11.8). Run with `PYTHONNOUSERSITE=1`.

## Folder layout (`/home/sbarua/AML/final_Project/`)
| Path | Content |
|---|---|
| `TCL/` | code (this repo) |
| `data/` | CIFAR-10, CIFAR-100 (torchvision format), `cifar10n/CIFAR-10_human.pt` |
| `labels/noise/` | shared noisy-label arrays (one per dataset/noise/seed, plus `cifar10n_worst.npy`) |
| `labels/splits/` | 45K/5K split per label file and seed (`train`/`val` indices) |
| `runs/<timestamp>-<run_name>/` | one folder per run: `history.jsonl`, `best.pth`, `results.json`, logs |
| `logs/<run_name>.log` | stdout of each run |

## What changed vs. upstream (shared, used by every method)
1. **45K/5K split** — `split_file` option; `create_dataset()` keeps only the `train` part for training and
   detection, and a separate `val_loader` reads the `val` part with **noisy** labels.
2. **No per-epoch test evaluation.** Each epoch logs noisy-validation accuracy, validation k-NN accuracy,
   detection AUROC (clean labels, diagnostic only), estimated clean ratio, epoch time and peak memory to
   `history.jsonl`.
3. **Checkpoint rule** — `best.pth` = best noisy-validation accuracy (ties keep the earlier epoch).
4. **Test once** — after the last epoch, `best.pth` is loaded and the test set is evaluated once →
   `results.json` (test acc, test k-NN acc, best epoch, actual noise rate, GPU-hours, peak memory).
5. **Method selector** — config keys `method` (`baseline | temporal | dual_signal | weighted_negative`),
   `beta`, `tau`, `neg_r`. Defaults reproduce original TCL.
6. **Hooks for the three modifications** (baseline behaviour unchanged):
   - 3.1 temporal → `TCL.postprocess_confidence()` in `models/tcl/tcl.py`
   - 3.2 two-signal → `TCL.noise_detect()` (original kept as `noise_detect_original()`)
   - 3.3 negative weighting → `forward_contrastive_loss(q1, q2, indices, q_logits1, q_logits2)` in
     `models/tcl/tcl_wrapper.py` (logits now passed in)
   - extra diagnostics → return a dict from `TCL.extra_epoch_stats()`; it is added to `history.jsonl`.

## Fixed training setting (team decision, all runs)
**1 GPU per run × batch 256 × lr 0.03** (= the paper's stated CIFAR setting). Four runs go in parallel,
one per GPU. `tools/launch.sh` uses `--nproc_per_node 1`; generated configs keep `batch_size: 256`,
`learning_rate: 0.03`, `num_devices: -1`. Do not change this for any run.

## Modifications
### 3.1 Temporal confidence smoothing — `models/tcl/temporal_confidence.py`
- Config: `method: temporal`, `beta: <0..1)`. `w_i(t) = beta * w_i(t-1) + (1 - beta) * w_i_raw(t)`.
- Starts at the first refresh whose w_i is used for correction (after epoch `warmup_epochs - 1`);
  that first value is raw. One update per refresh (= per epoch). History is a checkpointed buffer.
- The smoothed w_i is used everywhere TCL uses w_i (targets, and `scale1`/`scale2`).
- Logged per epoch: `auroc` (smoothed w_i), `auroc_raw`, `temporal_mean_abs_smoothed_minus_raw`,
  `temporal_mean_abs_change_used`. Raw vs smoothed snapshots: `temporal_snapshots/epochNNN.npz`.
- Verified: `beta: 0` is bit-identical to the baseline (losses at every iteration and w_i at every
  refresh) in deterministic mode.

### 3.2 Two-signal GMM noise detection — `models/tcl/dual_signal_noise_detector.py`
- Config: `method: dual_signal` (optional `dual_disable: true` = switched off, for checks).
- 2-component GMM on [prototype mismatch (TCL's own score), classifier mismatch 1 − p(y_i|x_i)],
  both min-max normalized. Clean component = smallest sum of the two means; w_i = its posterior.
- Global fit for CIFAR-10 configs; one fit per class when `sep_gmm: true` (CIFAR-100 configs).
- The original 1-D detector always runs; its output is the fallback (per fit: globally or per class)
  on error / non-convergence / constant signal (std < 1e-6). Fallbacks are counted.
- Logged per epoch: `auroc` (2-D w_i), `auroc_1d` (original detector, same epoch), `auroc_s2_only`,
  `dual_num_fallbacks` / `dual_num_fits`, `dual_total_fallbacks`, reasons, corr(s1, s2).
  2-D score snapshots for the scatter plot: `dual_snapshots/epochNNN.npz`.
- Verified: switched off is bit-identical to the baseline (deterministic mode). CIFAR-100 per-class
  mode: 100 fits per refresh, 0 fallbacks in the short test.
- Short-test observation (3 epochs, C10 sym90): 2-D AUROC 0.52 vs 1-D 0.67 — the GMM split off a pile
  of samples with s2 ≈ 1 instead of clean vs noisy. To be re-checked after a real warm-up (Step 7).

### 3.2 v2 — variants of the two-signal detector — `models/tcl/dual_signal_v2.py`
The original 3.2 (`method: dual_signal`) is unchanged and stays the main method. v2 is a separate,
documented attempt to fix its failure (on C10 sym90 the 2-D GMM split off the tight pile of noisy
samples instead of clean vs. noisy; AUROC 0.77 vs 0.95 for the 1-D detector).
- Config: `method: dual_signal_v2`, `dual_variant: rank_avg | diag_gmm | agree | warm_init`.
  - `rank_avg`: average of the two signals' ranks (0–1), then TCL's 1-D GMM.
  - `diag_gmm`: the original 2-D GMM with diagonal covariance.
  - `agree`: TCL's 1-D GMM on each signal separately, w = w1 · w2.
  - `warm_init`: full 2-D GMM, means initialised from the 1-D detector's clean/noisy split.
- Per class with `sep_gmm`, same fallback rule and counters as 3.2. Same diagnostics/snapshots.
- Unit tests: `python tools/test_dual_signal_v2.py [dual_snapshots_dir]`.
- Variant chosen on noisy validation accuracy at C10 sym50 seed 0 only (`runs/tuning_dual_v2/`).

### 3.2 v3 — history-based second signal (AUM) — `models/tcl/dual_signal_v3.py`
- Diagnostic option `aum_log: true` (any method): per-epoch margin logit(given) − max logit(other) from
  the per-epoch pass over all training images (memory loader, test transform, no gradient); AUM = its
  running mean from epoch 1 on. Logs corr(−AUM, signal 1/2), AUROC of AUM; snapshots `aum_snapshots/`.
  Note: Pleiss et al. average margins of the augmented training passes; we use the clean per-epoch pass.
- `method: dual_signal_v3`, `dual_v3_variant: agree | gmm2d`: signal 2' = min-max(−AUM) replaces the
  classifier-mismatch signal; `agree` = w1 · w_aum (two 1-D TCL GMMs), `gmm2d` = full 2-D GMM.
  Original detector until the first correction refresh (AUM needs history). Same per-class mode, fallback rule
  and counting as 3.2. Tests: `python tools/test_dual_signal_v3.py`.
- Gate (fixed before results): |corr(AUM, signal 1)| at C10 sym50 (mean over epochs 20/50/100) > 0.85 → no v3.
  Decision rule: v3 enters the grid only if its sym50 val beats both baseline and v2-agree by > 0.7 points.
- **Result: `dual_signal_v3.py` was built for the AUM test, but the gate stopped it (correlation 0.93), so it was not used in the final grid.**

### 3.3 Confidence-based negative-pair weighting — `models/tcl/weighted_contrastive_loss.py`
- Config: `method: weighted_negative`, `tau`, `neg_r`. A negative pair whose two images are both
  predicted with confidence > `tau` as the same class gets weight `neg_r` in the InfoNCE denominator
  (implemented as `+log(neg_r)` on its logit). Positive pair weight 1; self-pairs excluded.
- Predictions = mean softmax of both views, detached, from the same forward pass (in-batch negatives,
  no queue, so nothing is stale). Original `utils/infonce.InstanceLoss` is unchanged and is used
  during warm-up.
- Logged per epoch (means over iterations): fraction of down-weighted negative pairs, fraction of
  confident images, confidence distribution (mean, p90, > 0.5 / 0.8 / 0.9), and — using clean labels
  for diagnosis only — precision/recall of down-weighted pairs w.r.t. the true class. Feature k-NN:
  `val_knn_acc_noisy` per epoch, `test_knn_acc` at the end.
- Verified: `neg_r: 1` is bit-identical to the baseline (loss and gradients in a unit test with
  flagged pairs; full training in deterministic mode).
- Short-test observation: after 3 epochs no image reaches confidence 0.8 (mean 0.33), so with
  tau 0.8/0.9 nothing is down-weighted yet. A tau = 0.3 path test down-weighted 9.6% of pairs
  without errors (precision 19% early in training). Whether tau is reached later: Step 7.

## Checking a modification against the baseline
Normal GPU training is **not** bit-reproducible (cuDNN benchmark mode): two identical baseline runs
already differ from iteration 2. For equivalence checks only, add `deterministic: true` and
`debug_trace: true` to both configs (≈10% slower), then run
`python tools/compare_runs.py <run_dir_A> <run_dir_B>`. Real experiments run without these flags;
run-to-run GPU noise is part of the seed variance.

**Epoch budget (team decision, 2026-11-25): 100 epochs, 20 warm-up epochs, for every method and
dataset** — a reduced-budget comparison (paper: 200 epochs).

## Running many runs (survives disconnects)
`tools/start_queue.sh <name> <gpu ids> -- <configs...>` starts `tools/run_queue.py` inside a detached
tmux session `queue_<name>`: one run per GPU, the next config starts when a GPU is free (< 2 GB used),
finished runs (with `results.json`) are skipped, so the same command can be re-run after a crash.
Progress: `../logs/queue_<name>.txt`; per-run output: `../logs/<run_name>.log`; `tmux ls` lists sessions.

## Important code facts
- `main.py` ignores command-line flags: every setting lives in the `.yml` file.
- `batch_size` is **per GPU**, and the learning rate is scaled by `total_batch / 256`.
  1 GPU × 256 = paper setting (batch 256, lr 0.03).
- The detector (`psedo_labeling`) re-runs after every epoch (`reassign: 1`).
- Symmetric noise may re-draw the true class: nominal 90% ≈ 81% actual on CIFAR-10, ≈ 89% on CIFAR-100.

## How to run
```bash
conda activate tcl_env; export PYTHONNOUSERSITE=1
# 1. labels + splits (once)
python tools/prepare_labels.py --data_folder ../data --cifar10n ../data/cifar10n/CIFAR-10_human.pt --out ../labels
# 2. configs (one .yml per run)
python tools/make_configs.py --methods baseline --settings cifar10_sym90 --seeds 0 --epochs 100
# 3. launch on a free GPU (check nvidia-smi first — shared machine)
tools/launch.sh 0 configs_generated/baseline_cifar10_sym90_seed0.yml
```

## Results (`results/`)
| Path | Content |
|---|---|
| `results/grid/GRID_RESULTS.md` | **final table**: test accuracy, mean ± std over 3 seeds, difference from baseline |
| `results/grid/runs/<run>/` | `results.json` (final numbers) and `history.jsonl` (one row per epoch: val acc, AUROC, method diagnostics) for all 75 runs |
| `results/tuning/` | Step 7 tuning on CIFAR-10 sym90 (validation only) + plots |
| `results/tuning_dual_v2/` | the four 3.2 v2 variants; `agree` chosen by sym50 validation |
| `results/aum_check/` | AUM gate (3.2 v3 not used: corr(AUM, signal 1) = 0.93 > 0.85) |

Frozen settings (chosen on noisy validation only, before any test accuracy was read):
beta 0.5, tau 0.8, neg_r 0.5, dual v2 variant `agree`. Checkpoints, logs and data are not in this repo (too large).

## Demos (3 epochs, for the code videos)
`configs/demo/demo_{temporal,dual,weighted}.yml` are the frozen CIFAR-10 sym90 seed-0 configs with only
`epochs: 3` and `warmup_epochs: 2` (epoch 1 = warm-up, method on from epoch 2). `run_demo.sh` runs one and
prints one line per epoch showing the method is active:
```bash
bash configs/demo/run_demo.sh <gpu> configs/demo/demo_temporal.yml
```
The demo configs use paths relative to the repo root (`labels/...`, `./runs/demo`) and are run from the
repo root by `run_demo.sh`. The only machine-specific path is the data folder: set `DATA_DIR` (default
`./data`, the folder that contains `cifar-10-batches-py/`), e.g.
`DATA_DIR=/my/cifar bash configs/demo/run_demo.sh 0 configs/demo/demo_temporal.yml`.

## Paths for the real experiment configs
The label files and splits used in every run are in this repo: `labels/noise/*.npy` (incl. `cifar10n_worst.npy`)
and `labels/splits/*.npz` (`labels/label_summary.json` = nominal vs actual noise). They are identical to the
files our runs used, so you do not need to run `prepare_labels.py`.

The real experiment configs (`configs_grid/`, not in the repo) were made by `tools/make_configs.py`, which by
default writes absolute paths of our machine (`<parent of repo>/labels`, `/data`, `/runs`). On another
machine, generate them with your own paths, from the repo root:
```bash
python tools/make_configs.py --methods baseline temporal dual_signal dual_signal_v2 weighted_negative \
    --dual_variant agree --settings cifar10_sym90 --seeds 0 --epochs 100 \
    --labels_dir labels --data_folder ./data --output_root ./runs
tools/launch.sh 0 configs_generated/baseline_cifar10_sym90_seed0.yml
```
Or edit the four path keys in any `.yml` by hand: `data_folder`, `label_file`, `split_file`, `output_root`.
Nothing else needs to change.
