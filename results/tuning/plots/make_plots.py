"""Step 7 tuning plots + numbers. Uses validation numbers and clean-label diagnostics only (no test accuracy)."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
R = '/home/sbarua/AML/final_Project/runs/tuning'; OUT = R + '/plots'
RUNS = {'baseline': 'baseline_cifar10_sym90_seed0_tune',
        'temporal beta 0.5': 'temporal_cifar10_sym90_seed0_tune_beta05',
        'temporal beta 0.8': 'temporal_cifar10_sym90_seed0_tune_beta08',
        'dual-signal': 'dualsignal_cifar10_sym90_seed0_tune',
        'weighted tau 0.8': 'weightedneg_cifar10_sym90_seed0_tune_tau08',
        'weighted tau 0.9': 'weightedneg_cifar10_sym90_seed0_tune_tau09'}
H = {k: [json.loads(l) for l in open(f'{R}/{v}/history.jsonl')] for k, v in RUNS.items()}
GRAY, C1, C2 = '#8a8a85', '#2a78d6', '#eb6834'
PANELS = [('Temporal smoothing', ['baseline', 'temporal beta 0.5', 'temporal beta 0.8']),
          ('Two-signal detector', ['baseline', 'dual-signal']),
          ('Negative weighting', ['baseline', 'weighted tau 0.8', 'weighted tau 0.9'])]
COL = {'baseline': GRAY}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.8})

def panels(key, ylabel, fname, title, scale=100, ylim=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (ptitle, names) in zip(axes, PANELS):
        cols = [GRAY, C1, C2]
        for n, c in zip(names, cols):
            y = [h[key] * scale if h.get(key) is not None else np.nan for h in H[n]]
            ax.plot(range(len(y)), y, color=c, lw=2 if n != 'baseline' else 1.6, label=n)
        ax.axvline(20, color='#b9b8b0', ls='--', lw=1); ax.text(20.5, ax.get_ylim()[0], ' warm-up ends', fontsize=8, color='#6b6a65', va='bottom')
        ax.set_title(ptitle); ax.set_xlabel('epoch'); ax.legend(frameon=False, loc='lower right')
        if ylim: ax.set_ylim(*ylim)
    axes[0].set_ylabel(ylabel); fig.suptitle(title, fontweight='bold'); fig.tight_layout()
    fig.savefig(f'{OUT}/{fname}', dpi=150); plt.close(fig)

panels('val_acc_noisy', 'noisy validation accuracy (%)', '1_val_accuracy.png',
       'Validation accuracy over epochs (CIFAR-10, 90% noise, seed 0) - ceiling is about 19%', ylim=(9, 18))
panels('auroc', 'AUROC (1.0 = perfect clean/noisy split)', '2_auroc.png',
       'How well each run finds the clean images (AUROC of the w_i actually used)', scale=1, ylim=(0.45, 1.0))

# 3: dual-signal scatter at warm-up end and at the last epoch
d = f"{R}/{RUNS['dual-signal']}/dual_snapshots"
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
rng = np.random.RandomState(0); stats = {}
for ax, ep in zip(axes, [20, 100]):
    z = np.load(f'{d}/epoch{ep:03d}.npz'); s1, s2, cl = z['s1'], z['s2'], z['is_clean']
    idx = rng.permutation(len(s1))
    # one scatter call in random order, so neither group is always drawn on top
    ax.scatter(s1[idx], s2[idx], s=3, alpha=0.25, c=np.where(cl[idx], C1, C2), rasterized=True)
    for mask, c, lab in [(~cl, C2, 'noisy label'), (cl, C1, 'clean label')]:
        ax.scatter([], [], s=3, color=c, label=f'{lab} ({mask.mean()*100:.0f}%)')
    pred = z['w2d'] > 0.5
    stats[ep] = dict(auc_s1=roc_auc_score(cl, -s1), auc_s2=roc_auc_score(cl, -s2), auc_2d=roc_auc_score(cl, z['w2d']),
                     auc_1d=roc_auc_score(cl, z['w1d']), pred_clean_2d=pred.mean(), pred_clean_1d=(z['w1d'] > 0.5).mean(),
                     real_clean=cl.mean(), corr=np.corrcoef(s1, s2)[0, 1])
    ax.set_title(f'epoch {ep}: 2-D detector calls {pred.mean()*100:.0f}% clean (really {cl.mean()*100:.0f}%)')
    ax.set_xlabel('signal 1: prototype mismatch (low = looks clean)')
    leg = ax.legend(frameon=False, loc='lower right', markerscale=4)
    for lh in leg.legend_handles: lh.set_alpha(1)
axes[0].set_ylabel('signal 2: 1 - p(label) (low = looks clean)')
fig.suptitle('Two-signal detector: the two signals (one dot = one training image)', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/3_dual_signal_scatter.png', dpi=150); plt.close(fig)
json.dump({str(k): {a: float(b) for a, b in v.items()} for k, v in stats.items()}, open(f'{OUT}/dual_signal_stats.json', 'w'), indent=1)
print(json.dumps(stats, default=float, indent=1))
