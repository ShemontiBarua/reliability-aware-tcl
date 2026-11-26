"""[AML project] Unit tests for models/tcl/dual_signal_v3.py (CPU only)."""
import importlib.util, os, numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('v3', os.path.join(HERE, 'models/tcl/dual_signal_v3.py'))
v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
body = open(os.path.join(HERE, 'models/tcl/dual_signal_v3.py')).read().split('"""', 2)[2]
for other in ('temporal_confidence', 'dual_signal_noise_detector', 'dual_signal_v2', 'weighted_contrastive_loss'):
    assert other not in body, other
print('OK  no imports of other modification files')
rng = np.random.RandomState(0); N, C = 4000, 10
labels = rng.randint(0, C, N); clean = rng.rand(N) < 0.3
s1 = np.where(clean, rng.normal(.2, .05, N), rng.normal(.8, .05, N)).clip(0, 1); s1 = (s1 - s1.min()) / (s1.max() - s1.min())
aum = np.where(clean, rng.normal(3, .5, N), rng.normal(-2, .8, N))
fb = np.where(clean, .9, .1)
for sep in (False, True):
    for v in v3.VARIANTS:
        w, st, s2 = v3.dual_signal_v3_detect(v, s1, aum, labels, C, sep, fb)
        auc = roc_auc_score(clean, w)
        assert auc > .99 and st['dual_num_fallbacks'] == 0 and st['dual_num_fits'] == (C if sep else 1)
        assert roc_auc_score(clean, -s2) > .99   # s2 = minmax(-AUM): low = clean
        print(f'OK  sep_gmm={sep!s:5} {v:6} AUROC={auc:.3f} pred_clean={np.mean(w>.5):.3f} (real {clean.mean():.3f})')
s1f, af = s1.copy(), aum.copy(); m = np.isin(labels, (2, 5)); s1f[m] = .5; af[m] = 1.0
for v in v3.VARIANTS:
    w, st, _ = v3.dual_signal_v3_detect(v, s1f, af, labels, C, True, fb)
    assert st['dual_num_fallbacks'] == 2 and np.array_equal(w[m], fb[m]); print(f'OK  per-class fallback {v}: {st["dual_fallback_reasons"]}')
assert not v3.v3_active(18, 20) and v3.v3_active(19, 20) and v3.v3_active(50, 20); print('OK  switch-on rule (refresh after epoch 19 for warmup 20)')
print('ALL TESTS PASSED')
