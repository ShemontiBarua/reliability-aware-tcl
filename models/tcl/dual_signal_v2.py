"""[AML project] Modification 3.2 v2 - variants of the two-signal noise detector.

The original two-signal detector (dual_signal_noise_detector.py, method `dual_signal`) is NOT changed
and stays the main 3.2 method. This file adds four alternative ways to combine the same two signals,
selected with the config key `dual_variant` (method `dual_signal_v2`):

  signal 1 (s1) = prototype mismatch -gamma_{y_i}(x_i), min-max normalized  (TCL's own score)
  signal 2 (s2) = classifier mismatch 1 - p(y_i | x_i),  min-max normalized
  (low = looks clean, for both)

  rank_avg  : r1 = rank(s1), r2 = rank(s2), scaled to [0, 1] (computed over all samples, like TCL's
              min-max), score = (r1 + r2) / 2, then TCL's original 1-D GMM on that score.
  diag_gmm  : the original 2-D GMM, but covariance_type='diag'. Clean = smallest sum of means.
  agree     : TCL's 1-D GMM on s1 -> w1, TCL's 1-D GMM on s2 -> w2, w = w1 * w2.
  warm_init : 2-D GMM (full covariance) whose two means start at the mean (s1, s2) of the samples the
              original 1-D TCL detector calls clean (w > 0.5) / noisy (w <= 0.5).
              Clean = smallest sum of means (same rule as the original 2-D detector).

"TCL's original 1-D GMM" = GaussianMixture(n_components=2, random_state=0) on one column,
clean component = smallest mean, w = its posterior (exactly as in TCL.noise_detect_original).

Every variant works globally (CIFAR-10) or once per class (`sep_gmm: true`, CIFAR-100).
Fallback rule (same as the original 2-D detector): if a fit has too few samples, a constant signal
(std < 1e-6), raises an error, does not converge, or gives non-finite values, the original TCL 1-D
value is kept for that fit (globally or for that class), and the fallback is counted.

This file does not import any other modification file.
"""
import warnings
import numpy as np

EPS = 1e-8
MIN_STD = 1e-6
VARIANTS = ('rank_avg', 'diag_gmm', 'agree', 'warm_init')


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + EPS)


def rank01(x):
    """Ranks scaled to [0, 1]; ties get their average rank."""
    from scipy.stats import rankdata
    n = len(x)
    return (rankdata(x, method='average') - 1.0) / max(n - 1, 1)


def _gmm(X, **kw):
    """Fit a 2-component GMM with the shared failure checks. Returns (gm, None) or (None, reason)."""
    from sklearn.mixture import GaussianMixture
    from sklearn.exceptions import ConvergenceWarning
    if len(X) < 4:
        return None, 'too_few_samples'
    if np.any(X.std(axis=0) < MIN_STD):
        return None, 'constant_signal'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            gm = GaussianMixture(n_components=2, random_state=0, **kw).fit(X)
    except Exception as e:  # noqa: BLE001 - any fit error -> fallback
        return None, f'error:{type(e).__name__}'
    if not gm.converged_:
        return None, 'not_converged'
    return gm, None


def _posterior_clean(gm, X):
    clean = int(np.argmin(gm.means_.sum(axis=1)))
    w = gm.predict_proba(X)[:, clean]
    if not np.all(np.isfinite(w)):
        return None, 'non_finite'
    return w, {'means': gm.means_.tolist(), 'clean_component': clean}


def _fit_1d(x):
    """TCL's original 1-D detector on one score column."""
    gm, why = _gmm(x.reshape(-1, 1))
    if gm is None:
        return None, why
    return _posterior_clean(gm, x.reshape(-1, 1))


def _fit_group(variant, s1, s2, score_ra, w_orig):
    """One fit (all samples, or one class). Returns (w, info) or (None, reason)."""
    if variant == 'rank_avg':
        return _fit_1d(score_ra)
    if variant == 'agree':
        w1, i1 = _fit_1d(s1)
        if w1 is None:
            return None, 's1:' + i1
        w2, i2 = _fit_1d(s2)
        if w2 is None:
            return None, 's2:' + i2
        return w1 * w2, {'means': [i1['means'], i2['means']], 'mean_w1': float(w1.mean()),
                         'mean_w2': float(w2.mean())}
    X = np.stack([s1, s2], axis=1)
    if variant == 'diag_gmm':
        gm, why = _gmm(X, covariance_type='diag')
    elif variant == 'warm_init':
        c, n = w_orig > 0.5, w_orig <= 0.5
        if c.sum() == 0 or n.sum() == 0:
            return None, 'empty_init_group'
        gm, why = _gmm(X, covariance_type='full', means_init=np.stack([X[c].mean(0), X[n].mean(0)]))
    else:
        raise ValueError(f'unknown dual_variant {variant!r}; choose from {VARIANTS}')
    if gm is None:
        return None, why
    return _posterior_clean(gm, X)


def dual_signal_v2_detect(variant, s1, probs, labels, num_classes, sep_gmm, fallback_w):
    """
    variant    : one of VARIANTS
    s1         : (N,) prototype mismatch, already min-max normalized by TCL
    probs      : (N, C) classifier softmax (detached)
    labels     : (N,) given (noisy) labels
    fallback_w : (N,) original TCL 1-D detector output (fallback, and warm_init's starting split)
    Returns (w, stats, s2)
    """
    if variant not in VARIANTS:
        raise ValueError(f'unknown dual_variant {variant!r}; choose from {VARIANTS}')
    s1 = np.asarray(s1, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    s2 = minmax(1.0 - probs[np.arange(len(labels)), labels].astype(np.float64))
    fallback_w = np.asarray(fallback_w, dtype=np.float64).reshape(-1)
    score_ra = 0.5 * (rank01(s1) + rank01(s2)) if variant == 'rank_avg' else None
    w = fallback_w.copy()

    reasons, n_fits, n_fallbacks, global_info = {}, 0, 0, None
    groups = [np.where(labels == c)[0] for c in range(num_classes)] if sep_gmm else [np.arange(len(labels))]
    for idx in groups:
        if len(idx) == 0:
            continue
        n_fits += 1
        wc, info = _fit_group(variant, s1[idx], s2[idx],
                              None if score_ra is None else score_ra[idx], fallback_w[idx])
        if wc is None:
            n_fallbacks += 1
            reasons[info] = reasons.get(info, 0) + 1
            continue                       # keep original TCL value for these samples
        w[idx] = wc
        if not sep_gmm:
            global_info = info

    stats = {
        'dual_variant': variant,
        'dual_num_fits': n_fits,
        'dual_num_fallbacks': n_fallbacks,
        'dual_fallback_reasons': reasons,
        'dual_corr_s1_s2': float(np.corrcoef(s1, s2)[0, 1]) if s1.std() > 0 and s2.std() > 0 else None,
    }
    if global_info is not None:
        stats['dual_gmm_means'] = global_info['means']
        for k in ('mean_w1', 'mean_w2'):
            if k in global_info:
                stats['dual_' + k] = global_info[k]
    return w, stats, s2
