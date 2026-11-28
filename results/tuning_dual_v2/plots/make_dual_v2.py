"""Dual-signal v2 tuning: tables + AUROC plot. Validation numbers and clean-label diagnostics only (no test acc)."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/sbarua/AML/final_Project/runs'
ROWS = [('baseline', 'baseline'), ('original dual', 'dualsignal'), ('A rank_avg', 'dualv2-rankavg'),
        ('B diag_gmm', 'dualv2-diaggmm'), ('C agree', 'dualv2-agree'), ('D warm_init', 'dualv2-warminit')]
def find(prefix, s):
    for root in ('tuning_dual_v2', 'tuning'):
        d = f'{P}/{root}/{prefix}_cifar10_{s}_seed0_tune'
        if os.path.exists(d + '/results.json'): return d
COL = ['#8a8a85', '#e34948', '#2a78d6', '#eda100', '#1baf7a', '#6250d6']
out = {}; fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, s in zip(axes, ['sym50', 'sym90']):
    print(f'\n### CIFAR-10 {s}, seed 0')
    print('| Run | Best val (epoch) | Last 10 val | Final AUROC | Predicted clean % | Real clean % | Fallbacks |')
    print('|---|---|---|---|---|---|---|')
    for (name, pre), c in zip(ROWS, COL):
        d = find(pre, s)
        H = [json.loads(l) for l in open(d + '/history.jsonl')]; r = json.load(open(d + '/results.json'))
        v = np.array([h['val_acc_noisy'] for h in H]) * 100; L = H[-1]
        fb = f"{L['dual_total_fallbacks']} / {sum(h.get('dual_num_fits', 0) for h in H)}" if 'dual_total_fallbacks' in L else '–'
        row = dict(best=r['best_val_acc_noisy'] * 100, ep=r['best_epoch'], last10=v[-10:].mean(), auroc=L['auroc'],
                   pred=L['estimated_clean_ratio'] * 100, real=(1 - r['actual_noise_rate_train']) * 100, fb=fb,
                   auroc_max=max(h['auroc'] for h in H[20:]))
        out[f'{s}/{name}'] = row
        print(f"| {name} | {row['best']:.2f} ({row['ep']}) | {row['last10']:.2f} | {row['auroc']:.3f} | {row['pred']:.1f} | {row['real']:.1f} | {fb} |")
        ax.plot([h['auroc'] for h in H], color=c, lw=2.2 if name == 'C agree' else 1.6, label=name)
    ax.axvline(20, color='#b9b8b0', ls='--', lw=1)
    ax.set_title(f'CIFAR-10 {s}, seed 0'); ax.set_xlabel('epoch'); ax.set_ylim(0.45, 1.0)
    ax.grid(color='#e6e5e0'); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
axes[0].set_ylabel('AUROC (1.0 = perfect clean/noisy split)'); axes[1].legend(frameon=False, loc='lower left', ncol=2)
fig.suptitle('Two-signal detector variants: how well w_i finds the clean images (dashed line = warm-up ends)', fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.dirname(os.path.abspath(__file__)) + '/auroc_all_variants.png', dpi=150)
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/summary.json', 'w'), indent=1)
