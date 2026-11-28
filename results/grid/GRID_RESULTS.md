# Step 8 – Full grid results (75 runs, all finished 2026-11-27 07:18 UTC, 0 failures)

Test accuracy (%), mean ± std over 3 seeds. In brackets: mean difference from baseline, and in how many of the 3 seeds the method beat the baseline.
Settings (beta 0.5, tau 0.8, r 0.5, dual v2 = agree) were frozen before test accuracy was looked at.

| Method | C10 sym50 | C10 sym90 | C100 sym50 | C100 sym90 | C10N worst |
|---|---|---|---|---|---|
| Baseline | 92.60 ± 0.29 | 83.20 ± 0.63 | 70.46 ± 0.05 | 48.80 ± 0.64 | 88.48 ± 0.51 |
| Temporal (3.1) | 92.73 ± 0.23 (+0.13, 1/3) | 83.04 ± 1.06 (−0.16, 1/3) | 70.53 ± 0.41 (+0.07, 2/3) | 49.02 ± 0.90 (+0.22, 1/3) | 88.64 ± 0.60 (+0.16, 1/3) |
| Dual-signal (3.2) | 91.45 ± 0.19 (−1.15, 0/3) | 81.03 ± 0.87 (−2.17, 0/3) | 70.82 ± 0.19 (+0.36, 3/3) | 50.33 ± 0.71 (+1.53, 3/3) | 90.51 ± 1.04 (+2.03, 3/3) |
| Dual v2 agree (3.2 v2) | 92.70 ± 0.22 (+0.11, 2/3) | 84.08 ± 0.74 (+0.88, 3/3) | 71.51 ± 0.27 (+1.04, 3/3) | 40.03 ± 2.09 (−8.77, 0/3) | 91.36 ± 0.10 (+2.87, 3/3) |
| Weighted negatives (3.3) | 92.60 ± 0.38 (+0.01, 2/3) | 84.74 ± 1.00 (+1.54, 2/3) | 70.64 ± 0.19 (+0.18, 3/3) | 49.20 ± 0.51 (+0.40, 2/3) | 88.92 ± 0.28 (+0.43, 2/3) |

Diagnostic plots and the C100 sym90 dual-v2 investigation: still to do (Step 9).
