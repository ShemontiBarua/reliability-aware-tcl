"""[AML project] Modification 3.2 v3 - two-signal detector with a HISTORY-based second signal.

The original two-signal detector (dual_signal_noise_detector.py) and v2 (dual_signal_v2.py) are not
changed. v3 replaces signal 2 (classifier mismatch of the current epoch) by the area under the margin
(AUM, Pleiss et al., NeurIPS 2020):

  margin_i(t) = logit_t(given label) - max logit_t(other classes)     (computed in tcl.py, detached)
  AUM_i       = mean of margin_i over the epochs trained so far          (computed in tcl.py)
  signal 1    = prototype mismatch -gamma_{y_i}(x_i), min-max normalized  (TCL's own score)
  signal 2'   = min-max normalized (-AUM)                                 (low = looks clean)

Config: `method: dual_signal_v3`, `dual_v3_variant`:
  agree : TCL's 1-D GMM on signal 1 -> w1, TCL's 1-D GMM on signal 2' -> w_aum, w = w1 * w_aum
  gmm2d : 2-component full-covariance 2-D GMM on [signal 1, signal 2']; clean = smallest sum of means

Warm-up: AUM needs history, so the original TCL detector is used until the first refresh whose w_i is
used for label correction (after epoch warmup_epochs - 1, the same switch-on point as 3.1); see
`v3_active`. Works globally or per class (`sep_gmm`). Fallback rule and counting are the same as 3.2:
too few samples, constant signal (std < 1e-6), error, no convergence, non-finite -> keep the original
TCL value for that fit (globally or for that class) and count it.

This file does not import any other modification file.
"""
import warnings
import numpy as np

EPS = 1e-8
MIN_STD = 1e-6
VARIANTS = ('agree', 'gmm2d')


def v3_active(epochs_done, warmup_epochs):
    """True from the refresh after epoch warmup_epochs - 1 (its w_i is the first one used)."""
    return (epochs_done + 1) >= warmup_epochs


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + EPS)


def _gmm(X, **kw):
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
    return w, {'means': gm.means_.tolist()}


def _fit_1d(x):
    """TCL's original 1-D detector on one score column (clean = smaller mean)."""
    gm, why = _gmm(x.reshape(-1, 1))
    if gm is None:
        return None, why
    return _posterior_clean(gm, x.reshape(-1, 1))


def _fit_group(variant, s1, s2):
    if variant == 'agree':
        w1, i1 = _fit_1d(s1)
        if w1 is None:
            return None, 's1:' + i1
        w2, i2 = _fit_1d(s2)
        if w2 is None:
            return None, 'aum:' + i2
        return w1 * w2, {'means': [i1['means'], i2['means']], 'mean_w1': float(w1.mean()),
                         'mean_w_aum': float(w2.mean())}
    X = np.stack([s1, s2], axis=1)
    gm, why = _gmm(X, covariance_type='full')
    if gm is None:
        return None, why
    return _posterior_clean(gm, X)


def dual_signal_v3_detect(variant, s1, aum, labels, num_classes, sep_gmm, fallback_w):
    """
    variant    : 'agree' | 'gmm2d'
    s1         : (N,) prototype mismatch, min-max normalized by TCL
    aum        : (N,) area under the margin (higher = more likely clean)
    labels     : (N,) given (noisy) labels
    fallback_w : (N,) original TCL 1-D detector output
    Returns (w, stats, s2_aum)
    """
    if variant not in VARIANTS:
        raise ValueError(f'unknown dual_v3_variant {variant!r}; choose from {VARIANTS}')
    s1 = np.asarray(s1, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    s2 = minmax(-np.asarray(aum, dtype=np.float64).reshape(-1))
    w = np.asarray(fallback_w, dtype=np.float64).reshape(-1).copy()

    reasons, n_fits, n_fallbacks, global_info = {}, 0, 0, None
    groups = [np.where(labels == c)[0] for c in range(num_classes)] if sep_gmm else [np.arange(len(labels))]
    for idx in groups:
        if len(idx) == 0:
            continue
        n_fits += 1
        wc, info = _fit_group(variant, s1[idx], s2[idx])
        if wc is None:
            n_fallbacks += 1
            reasons[info] = reasons.get(info, 0) + 1
            continue
        w[idx] = wc
        if not sep_gmm:
            global_info = info

    stats = {'dual_v3_variant': variant, 'dual_num_fits': n_fits, 'dual_num_fallbacks': n_fallbacks,
             'dual_fallback_reasons': reasons,
             'dual_corr_s1_s2': float(np.corrcoef(s1, s2)[0, 1]) if s1.std() > 0 and s2.std() > 0 else None}
    if global_info is not None:
        stats['dual_gmm_means'] = global_info['means']
        for k in ('mean_w1', 'mean_w_aum'):
            if k in global_info:
                stats['dual_' + k] = global_info[k]
    return w, stats, s2
