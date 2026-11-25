"""[AML project] Unit tests for models/tcl/dual_signal_v2.py (CPU only, no training).
Usage: python tools/test_dual_signal_v2.py [dual_snapshots_dir]
The optional snapshot preview uses clean labels for DIAGNOSIS only."""
import importlib.util, os, sys, numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('v2', os.path.join(HERE, 'models/tcl/dual_signal_v2.py'))
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
src = open(os.path.join(HERE, 'models/tcl/dual_signal_v2.py')).read()
for other in ('temporal_confidence', 'dual_signal_noise_detector', 'weighted_contrastive_loss'):
    assert other not in src.split('"""', 2)[2], f'imports {other}'
print('OK  no imports of other modification files')

def probs_from_s2(s2, labels, C):
    p = np.full((len(s2), C), 0.0); p[np.arange(len(s2)), labels] = 1 - s2
    return p

rng = np.random.RandomState(0)
N, C = 4000, 10
labels = rng.randint(0, C, N); clean = rng.rand(N) < 0.3
s1 = np.where(clean, rng.normal(.2, .05, N), rng.normal(.8, .05, N)).clip(0, 1)
s2 = np.where(clean, rng.normal(.15, .05, N), rng.normal(.7, .1, N)).clip(0, 1)
s1 = (s1 - s1.min()) / (s1.max() - s1.min())
fb = np.where(clean, .9, .1).astype(float)
for sep in (False, True):
    for v in v2.VARIANTS:
        w, st, s2o = v2.dual_signal_v2_detect(v, s1.copy(), probs_from_s2(s2, labels, C), labels, C, sep, fb.copy())
        auc = roc_auc_score(clean, w)
        assert auc > 0.99 and np.all((w >= 0) & (w <= 1)) and st['dual_num_fallbacks'] == 0, (v, sep, auc, st)
        assert st['dual_num_fits'] == (C if sep else 1)
        print(f'OK  separable data  sep_gmm={sep!s:5} {v:9}  AUROC={auc:.3f}  pred_clean={np.mean(w>0.5):.3f} (real {clean.mean():.3f})  fits={st["dual_num_fits"]}')

# fallback: classes 3 and 7 constant in both signals -> original value kept + counted
s1f, s2f = s1.copy(), s2.copy()
for c in (3, 7):
    s1f[labels == c] = 0.5; s2f[labels == c] = 0.5
for v in v2.VARIANTS:
    w, st, _ = v2.dual_signal_v2_detect(v, s1f, probs_from_s2(s2f, labels, C), labels, C, True, fb)
    m = np.isin(labels, (3, 7))
    assert st['dual_num_fallbacks'] == 2 and np.array_equal(w[m], fb[m]), (v, st)
    print(f'OK  fallback per class {v:9}  fallbacks=2/10  reasons={st["dual_fallback_reasons"]}  original kept')
# global fallback
w, st, _ = v2.dual_signal_v2_detect('diag_gmm', np.full(N, .5), probs_from_s2(np.full(N, .5), labels, C), labels, C, False, fb)
assert st['dual_num_fallbacks'] == 1 and np.array_equal(w, fb); print('OK  global fallback (constant signal)')
w, st, _ = v2.dual_signal_v2_detect('warm_init', s1, probs_from_s2(s2, labels, C), labels, C, False, np.full(N, .9))
assert st['dual_fallback_reasons'] == {'empty_init_group': 1}; print('OK  warm_init with empty init group -> fallback')
try:
    v2.dual_signal_v2_detect('nope', s1, probs_from_s2(s2, labels, C), labels, C, False, fb); raise SystemExit('no error')
except ValueError:
    print('OK  unknown variant raises')
# agree == product of the two 1-D TCL fits; 1-D fit on s1 == TCL original formula
from sklearn.mixture import GaussianMixture
gm = GaussianMixture(2, random_state=0).fit(s1[:, None]); pdf = gm.predict_proba(s1[:, None])
w_tcl = (pdf / pdf.sum(1)[:, None])[:, np.argmin(gm.means_)]
w1, _ = v2._fit_1d(s1); assert np.allclose(w1, w_tcl); print('OK  1-D fit == TCL original detector formula')

if len(sys.argv) > 1:
    print('\nPreview on saved scores from the C10 sym90 tuning run (diagnosis only, clean labels):')
    for ep in (20, 100):
        z = np.load(os.path.join(sys.argv[1], f'epoch{ep:03d}.npz')); cl = z['is_clean']; lab = z['labels']
        P = probs_from_s2(z['s2'], lab, 10)
        print(f' epoch {ep}: real clean {cl.mean():.3f} | original 1-D AUROC {roc_auc_score(cl, z["w1d"]):.3f} pred {np.mean(z["w1d"]>.5):.3f}'
              f' | original 2-D AUROC {roc_auc_score(cl, z["w2d"]):.3f} pred {np.mean(z["w2d"]>.5):.3f}')
        for v in v2.VARIANTS:
            w, st, _ = v2.dual_signal_v2_detect(v, z['s1'], P, lab, 10, False, z['w1d'])
            print(f'   {v:9} AUROC {roc_auc_score(cl, w):.3f}  pred_clean {np.mean(w>.5):.3f}  mean_w {w.mean():.3f}  fallbacks {st["dual_num_fallbacks"]}')
print('\nALL TESTS PASSED')
