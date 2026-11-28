# Step 7 – Tuning results (so far)

**Setting:** CIFAR-10, 90% symmetric noise, seed 0, 100 epochs (first 20 = warm-up).
6 runs, one per setting. All runs finished with no errors.

**Rules we followed**
- We pick settings with **validation accuracy only**. Validation labels are noisy, like the training labels.
- **No test accuracy is shown here.** We look at the test set only after all settings are frozen.
- "AUROC" and "% truly same class" use the clean labels. We use them **only to understand** what a method does, never to pick a setting.

**Words used below**
- **val acc** = accuracy on the 5,000 validation images, measured against their noisy labels.
- **w_i** = TCL's score for each training image: "how likely is this label correct?" (0 = wrong, 1 = correct).
- **AUROC** = how well w_i separates images with correct labels from images with wrong labels.
  1.0 = perfect, 0.5 = random guessing.
- **k-NN acc** = validation accuracy of a simple "look at the nearest images" classifier built on the learned features.
  It tells us how good the features are.

---

## PART 0 – Baseline (original TCL)

| Best val acc (epoch) | Mean of last 10 epochs | Final AUROC | Time per epoch | Peak GPU memory |
|---|---|---|---|---|
| 16.80% (epoch 98) | 16.58% | 0.957 | 43.4 s | 18.6 GB |

- The model gets about 16.8% on noisy validation labels. That is close to the best possible (about 19%; see Part 5).
- An AUROC of 0.957 means TCL is already very good at telling correct labels from wrong ones.
- One run of 100 epochs takes about 72 minutes on one GPU.

---

## PART 1 – Temporal smoothing (modification 3.1)

| Run | Best val acc | Mean last 10 epochs | Final AUROC (raw w_i) | Final AUROC (smoothed w_i) | Average change \|w_new − w_raw\| |
|---|---|---|---|---|---|
| Baseline | 16.80% | 16.58% | 0.957 | – | – |
| beta 0.5 | **16.80%** | **16.60%** | 0.955 | **0.968** | 0.030 (0.011 at the end) |
| beta 0.8 | 16.62% | 16.45% | 0.957 | **0.974** | 0.052 (0.019 at the end) |

(The average change is averaged over epochs 20–100. The number in brackets is the last epoch.)

**a) What it does.**
TCL gives every image a new w_i after each epoch, and w_i can jump around.
This method mixes the new w_i with the old one, so it changes more slowly:
`w_new = beta × w_old + (1 − beta) × w_raw`.

**b) Did it work?** **Partly yes.**
- The smoothed w_i finds the correct labels **better** than the raw w_i (AUROC 0.968–0.974 vs 0.955–0.957). So the idea works.
- But validation accuracy did **not** go up. Beta 0.5 is equal to the baseline (16.80%), and beta 0.8 is a bit lower.
- The difference is too small to call a win (see Part 5).

**c) Which beta is better?** **beta 0.5.**
- It has the higher validation accuracy (16.80% vs 16.62%; last 10 epochs 16.60% vs 16.45%).
- Beta 0.8 has a slightly higher AUROC, but AUROC uses clean labels, so we are not allowed to choose by it.
- Beta 0.8 also reacts more slowly: w_i stays further from the newest value (0.052 vs 0.030).

---

## PART 2 – Two-signal detector (modification 3.2)

| Run | Best val acc | Mean last 10 epochs | Final AUROC | Predicted clean % | Real clean % | Fallbacks | Correlation of the 2 signals |
|---|---|---|---|---|---|---|---|
| Baseline | 16.80% | 16.58% | 0.957 | 26% | 18.5% | – | – |
| Dual-signal | 16.76% | **16.12%** | **0.768** | **60%** | 18.5% | 0 of 101 fits | 0.90 at the end (up to 0.98 during training) |

**How good is each signal alone? (AUROC, computed from the saved scores)**

| | Epoch 20 (end of warm-up) | Epoch 100 (end) |
|---|---|---|
| Signal 1 alone (TCL's prototype mismatch) | 0.914 | **0.967** |
| Signal 2 alone (classifier: 1 − p(label)) | 0.897 | 0.937 |
| TCL's normal 1-D detector (signal 1 + 1-D GMM) | 0.879 | 0.950 |
| **Both together (our 2-D GMM)** | 0.875 | **0.782** |

(The log file says 0.768 at epoch 100, and the saved scores give 0.782. We have not checked yet why they differ a little. It does not change the conclusion.)

**a) What it does.**
TCL uses one clue to decide whether a label is correct (signal 1).
We added a second clue: how much the classifier disagrees with the label (signal 2).
A 2-D GMM looks at both clues and splits the images into two groups: "clean" and "noisy".

**b) Did it work?** **No.**
- **Each clue alone is good** (0.94–0.97). But together, the 2-D detector is **much worse** (0.78), and it gets worse every epoch after about epoch 55 (see plot 2).
- It thinks **60%** of the images are clean, but only **18.5%** really are. So the model learns from many wrong labels.
- The last-10-epochs validation accuracy is the lowest of all runs (16.12%), and it drops near the end.
- The GMM itself never failed technically: 0 fallbacks.

**c) Why it failed (simple words).**
- The two clues say almost the same thing (correlation 0.90–0.98). So the second clue adds very little new information.
- Look at plot 3:
  - At epoch 100 the noisy images (orange) form one very tight pile in the top-right corner.
  - Everything else (all the clean images **and** many noisy ones) is spread out in a long, wide cloud.
  - The GMM puts the tight pile in one group and the whole wide cloud in the other group, and calls that cloud "clean".
  - So it splits "tight pile vs. everything else", not "clean vs. noisy".

**Everyday example:**
You want to sort good apples from bad ones, so you look at "colour" and "smell".
But colour and smell almost always agree, so the second clue tells you nothing new.
Then the sorting machine notices that the rotten apples are all exactly the same and sit in one tight heap.
It puts that heap in one box and every other apple in the "good" box, including many bad ones.
The machine found the heap, not the good apples.

The planned method is kept **unchanged** and is reported as a negative result.

---

## PART 3 – Negative weighting (modification 3.3)

| Run | Best val acc | Mean last 10 epochs | % confident images | % negative pairs down-weighted | % of down-weighted pairs truly same class | k-NN acc (best / last 10) |
|---|---|---|---|---|---|---|
| Baseline | 16.80% | 16.58% | – | – | – | 16.54% / 16.33% |
| tau 0.8, r 0.5 | **16.74%** | **16.58%** | 41% avg, 59% at end | 2.1% avg, 3.7% at end | **95%** | 16.60% / 16.17% |
| tau 0.9, r 0.5 | 16.72% | 16.52% | 23% avg, 41% at end | 0.8% avg, 1.9% at end | **98%** | 16.70% / 16.32% |

("avg" = average over epochs 20–100, when the method is switched on. "% truly same class" uses clean labels, so it is only a check.)

**a) What it does.**
Contrastive learning pushes different images away from each other.
But if two images are clearly the same class, pushing them apart is wrong.
So if the model is confident (probability > tau) that two images have the same class, we push them apart less (weight r = 0.5 instead of 1).

**b) Did it work?** **It works as designed, but there is no clear gain yet.**
- It finds the right pairs: 95–98% of the down-weighted pairs really are the same class.
- It does act: after warm-up the model becomes confident, and by the end 2–4% of pairs are down-weighted.
- Validation accuracy and k-NN accuracy are equal to the baseline (differences of 0.1–0.2 points are noise).
- One reason: it only touches a few % of pairs, so its effect is small.

**c) Which tau is better?** **tau 0.8.**
- It has slightly higher validation accuracy (16.74% vs 16.72%; last 10 epochs 16.58% vs 16.52%). This is almost a tie.
- tau 0.8 acts on about twice as many pairs (3.7% vs 1.9%) and is still 95% correct. So it does more, with almost no extra mistakes.
- Note: we only tried r = 0.5, so r is not tuned yet.

---

## PART 4 – Summary

| Modification | Built? | Switched-off check passed? | Working as intended? | Better than baseline on val? | One-line comment |
|---|---|---|---|---|---|
| 3.1 Temporal smoothing | Yes | Yes (beta 0 = exactly the baseline) | **Yes** | **No** (equal: 16.80 vs 16.80) | Better clean/noisy separation, but this does not show up in val accuracy. Choose beta 0.5. |
| 3.2 Two-signal detector | Yes | Yes (off = exactly the baseline) | **No** | **No** (16.76; last 10 epochs lower) | The 2-D GMM splits "tight pile vs. the rest", not clean vs. noisy. Negative result. |
| 3.3 Negative weighting | Yes | Yes (r 1 = exactly the baseline) | **Yes** | **No** (equal: 16.74 vs 16.80) | Picks the right pairs (95% correct), but touches only a few % of them. Choose tau 0.8. |

"Exactly the baseline" means every loss value at every training step and every w_i were identical, checked in a deterministic test run.

---

## PART 5 – Important note on validation accuracy

- With 90% noise, about 81% of the validation labels are **wrong**. A perfect model can only "agree" with about 19% of them.
  So every run sits around 16–17%, and that is normal.
- With 5,000 validation images, the measurement itself wobbles by about **±0.5 points** from luck alone.
- Our differences are only 0.1–0.2 points, **smaller than this wobble**. So on this setting we cannot say any method is better or worse.
- The full experiment (5 datasets × 3 seeds) is needed to see real differences, especially on 50% noise, where validation is much more informative.

---

## Plots (in `plots/`)

1. `1_val_accuracy.png` – validation accuracy over epochs, one panel per modification. All lines overlap; dual-signal drops near the end.
2. `2_auroc.png` – AUROC over epochs:
   - temporal is above the baseline
   - weighted is the same as the baseline
   - dual-signal falls after about epoch 55
3. `3_dual_signal_scatter.png` – signal 1 vs. signal 2 for every training image (blue = correct label, orange = wrong label), at epoch 20 and epoch 100.

Plot code: `plots/make_plots.py`. Exact dual-signal numbers: `plots/dual_signal_stats.json`.

## Values proposed for freezing (not frozen yet)
**beta = 0.5, tau = 0.8, r = 0.5.** These are waiting for the team's OK.
