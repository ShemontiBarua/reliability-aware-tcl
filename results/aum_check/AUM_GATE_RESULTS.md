# v3 Stage 1 – Is AUM a new clue? (gate check)

**What we did.** We ran the normal baseline twice (CIFAR-10 sym50 and sym90, seed 0, 100 epochs) with AUM logging switched on. AUM logging does not change training.
- **AUM** = for each image, how much the model prefers the given label over the best other label, averaged over all epochs so far.
- High AUM = the label is probably correct.
- Our AUM uses the clean pass over every image after each epoch. The AUM paper (Pleiss et al., 2020) uses the augmented training passes.

**Gate (fixed before results).** We took |correlation(AUM, signal 1)| at sym50 and averaged it over epochs 20, 50 and 100. If the average is above 0.85, we stop and run no v3.

## Results
"Corr" means correlation with −AUM. AUROC uses clean labels, for diagnosis only.

| Setting | Epoch | Corr with signal 1 | Corr with signal 2 | AUROC of AUM alone | AUROC signal 1 | AUROC signal 2 |
|---|---|---|---|---|---|---|
| sym50 | 20 | 0.937 | 0.927 | 0.981 | 0.977 | 0.979 |
| sym50 | 50 | 0.927 | 0.953 | 0.993 | 0.986 | 0.991 |
| sym50 | 100 | 0.937 | 0.964 | 0.996 | 0.991 | 0.995 |
| sym90 | 20 | 0.830 | 0.813 | 0.929 | 0.920 | 0.901 |
| sym90 | 50 | 0.893 | 0.893 | 0.967 | 0.965 | 0.972 |
| sym90 | 100 | 0.904 | 0.909 | 0.980 | 0.982 | 0.986 |

**Gate value (sym50): mean |corr| = 0.933, which is above 0.85. Decision: STOP, no v3.**
For comparison, the same number at sym90 is 0.876.

## What this means (easy English)
- AUM is a very good clue by itself: AUROC 0.98–0.996 at sym50.
- But it says almost the same thing as the two clues we already have (correlation 0.93–0.96). The two old clues also agree with each other (0.95–0.98).
- So all three clues mostly point at the same images. Adding AUM would add almost no new information.
- Too little new information is the same reason the original two-signal detector failed.
- Result: the grid runs with **v2 variant C (agree)**, as planned. v3 is reported as an exploration that was stopped at the gate.

Data: `aum_snapshots/epochNNN.npz` (per-image margin, AUM, signal 1, signal 2, w_i, clean flag) and `history.jsonl` in each run folder.
