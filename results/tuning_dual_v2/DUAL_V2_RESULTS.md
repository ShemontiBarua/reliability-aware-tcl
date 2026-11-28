# Two-signal detector v2 – tuning results

**What we tested.** Four new ways (A–D) to combine the two clues. The original dual-signal is unchanged and stays the main method.
- **Setting:** CIFAR-10, seed 0, 100 epochs (20 warm-up).
- **How we chose:** by noisy validation accuracy at **sym50 only**.
- **What is not shown:** no test accuracy.
- **Clean labels:** AUROC and "real clean %" use clean labels. We use them only to understand the methods, never to choose.

**Clues and scores**
- **Signal 1** = TCL's own clue (prototype mismatch).
- **Signal 2** = the classifier's clue (1 − p(label)).
- **w_i** = the score each image gets for "my label is probably correct". In the tables, "predicted clean %" = share of images with w_i > 0.5.

**The four variants**
- **A rank_avg:** average the two clues' ranks, then use TCL's normal 1-D detector on that score.
- **B diag_gmm:** the original 2-D detector, made simpler.
- **C agree:** run TCL's detector on each clue separately. An image counts as clean only if both say clean.
- **D warm_init:** the original 2-D detector, started from TCL's own clean/noisy split.

## CIFAR-10 sym50 (used to choose)
| Run | Best val (epoch) | Last 10 val | Final AUROC | Predicted clean % | Real clean % | Fallbacks |
|---|---|---|---|---|---|---|
| Baseline | 50.72 (92) | **50.51** | 0.966 | 58.1 | 54.8 | – |
| Original dual | 50.44 (91) | 50.23 | 0.899 | 64.5 | 54.8 | 0 / 101 |
| A rank_avg | 50.62 (97) | 50.27 | **0.995** | 49.7 | 54.8 | 0 / 101 |
| B diag_gmm | 50.52 (95) | 50.22 | 0.929 | 61.3 | 54.8 | 0 / 101 |
| **C agree** | **50.88 (100)** | 50.47 | 0.967 | 57.9 | 54.8 | 0 / 101 |
| D warm_init | 50.36 (99) | 50.10 | 0.903 | 64.0 | 54.8 | 0 / 101 |

## CIFAR-10 sym90 (shown only; not used to choose)
| Run | Best val (epoch) | Last 10 val | Final AUROC | Predicted clean % | Real clean % | Fallbacks |
|---|---|---|---|---|---|---|
| Baseline | 16.80 (98) | 16.58 | 0.957 | 26.2 | 18.5 | – |
| Original dual | 16.76 (84) | 16.12 | 0.768 | 60.2 | 18.5 | 0 / 101 |
| A rank_avg | 16.86 (84) | 16.17 | 0.954 | 51.9 | 18.5 | 0 / 101 |
| B diag_gmm | 16.70 (79) | 16.46 | 0.836 | 47.7 | 18.5 | 0 / 101 |
| C agree | 16.78 (89) | 16.56 | **0.961** | **26.0** | 18.5 | 0 / 101 |
| D warm_init | 16.64 (85) | 15.78 | 0.752 | 62.4 | 18.5 | 0 / 101 |

Validation wobble from luck alone is about ±0.7 points at sym50 and ±0.5 points at sym90. Almost all the gaps above are smaller than that.

## Did each variant fix the problem?

**A rank_avg – half fixed.**
- It ranks the images best of all (AUROC 0.995 at sym50, 0.954 at sym90).
- But ranks are spread evenly, so the 1-D detector cuts them near the middle. It always calls about 50% of images clean.
- That is roughly right at sym50 (real 55%), but badly wrong at sym90 (real 18.5%), so validation drops near the end.

**B diag_gmm – not fixed, only slowed down.**
- The simpler detector fails more slowly, but AUROC still falls (0.84 at sym90).
- It still calls far too many images clean (48% vs 18.5%).

**C agree – fixed, but mostly by acting like the baseline.**
- AUROC stays high and does not fall (0.967 / 0.961). Its predicted clean % is almost the same as the baseline's.
- Why: signal 2 says "clean" for nearly every image that signal 1 already calls clean. So w_i ends up almost the same as TCL's own score. The average difference is only 0.001 at sym50 and 0.009 at sym90.
- So it is safe, but the second clue adds very little.

**D warm_init – not fixed.**
- A good starting point does not help: the detector drifts back to the same bad split as the original.
- At sym90 it is the worst of all (AUROC 0.75, 62% called clean, last-10 val 15.78).

## Chosen variant (by sym50 validation): **C agree**
- **Best val:** C is the highest of all six runs at sym50 (50.88).
- **Last-10 val:** C is the best of the variants (50.47); only the baseline is slightly higher (50.51).
- **Fairness note:** C's gain over the baseline is within luck, and C behaves almost like the baseline.

![AUROC](plots/auroc_all_variants.png)
