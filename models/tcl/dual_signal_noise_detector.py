"""[AML project] Modification 3.2 - Two-signal GMM noise detection (owner: see README_AML.md).

Original TCL fits a 2-component GMM on ONE score per image (prototype mismatch). Here the GMM is
fitted on TWO scores together (an N x 2 matrix):
  (a) prototype mismatch  = -gamma_{y_i}(x_i), min-max normalized  (exactly TCL's score)
  (b) classifier mismatch = 1 - p_theta(y_i | x_i), min-max normalized (+ small epsilon)
The clean component is the one with the smallest SUM of its two means; w_i is its posterior.

Works globally (CIFAR-10 configs) and per class (`sep_gmm: true`, CIFAR-100 configs).
Fallback: if the fit raises an error, does not converge, or a signal is (almost) constant
(std < 1e-6), the original 1-D TCL value is used for that fit (globally or for that class),
and the fallback is counted. Inputs are detached (computed under torch.no_grad()).

This file does not import any other modification file.
"""
import warnings
import numpy as np

EPS = 1e-8
MIN_STD = 1e-6


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + EPS)


def _fit_2d(X):
    """Returns (w_clean, info) or (None, reason) on failure."""
    from sklearn.mixture import GaussianMixture
    from sklearn.exceptions import ConvergenceWarning
    if len(X) < 4:
        return None, 'too_few_samples'
    if X[:, 0].std() < MIN_STD or X[:, 1].std() < MIN_STD:
        return None, 'constant_signal'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            gm = GaussianMixture(n_components=2, random_state=0).fit(X)
    except Exception as e:  # noqa: BLE001 - any fit error -> fallback
        return None, f'error:{type(e).__name__}'
    if not gm.converged_:
        return None, 'not_converged'
    clean = int(np.argmin(gm.means_.sum(axis=1)))
    w = gm.predict_proba(X)[:, clean]
    if not np.all(np.isfinite(w)):
        return None, 'non_finite'
    return w, {'means': gm.means_.tolist(), 'clean_component': clean}


def dual_signal_detect(s1, probs, labels, num_classes, sep_gmm, fallback_w):
    """
    s1         : (N,) prototype mismatch, already min-max normalized by TCL
    probs      : (N, C) classifier softmax (detached)
    labels     : (N,) given (noisy) labels
    fallback_w : (N,) original TCL 1-D detector output (used where a 2-D fit fails)
    Returns (w, stats, s2)
    """
    s1 = np.asarray(s1, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    s2 = minmax(1.0 - probs[np.arange(len(labels)), labels].astype(np.float64))
    X = np.stack([s1, s2], axis=1)
    w = np.array(fallback_w, dtype=np.float64, copy=True)

    reasons = {}
    n_fits, n_fallbacks = 0, 0
    groups = [np.where(labels == c)[0] for c in range(num_classes)] if sep_gmm else [np.arange(len(labels))]
    global_info = None
    for idx in groups:
        if len(idx) == 0:
            continue
        n_fits += 1
        wc, info = _fit_2d(X[idx])
        if wc is None:
            n_fallbacks += 1
            reasons[info] = reasons.get(info, 0) + 1
            continue                       # keep original TCL value for these samples
        w[idx] = wc
        if not sep_gmm:
            global_info = info

    stats = {
        'dual_num_fits': n_fits,
        'dual_num_fallbacks': n_fallbacks,
        'dual_fallback_reasons': reasons,
        'dual_corr_s1_s2': float(np.corrcoef(s1, s2)[0, 1]) if s1.std() > 0 and s2.std() > 0 else None,
    }
    if global_info is not None:
        stats['dual_gmm_means'] = global_info['means']
    return w, stats, s2
