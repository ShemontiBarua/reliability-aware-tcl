"""[AML project] Generate one .yml per run (main.py ignores command-line flags).

Base configs are the official ones from models/tcl/configs/:
  cifar10 / cifar10n -> cifar10_90_prer18.yml
  cifar100           -> cifar100_90_prer18.yml   (sep_gmm: true, scale2: 1.0)
Only the keys below are overridden; everything else stays as released.

Example:
  python tools/make_configs.py --methods baseline --settings cifar10_sym90 --seeds 0 \
      --epochs 100 --out configs_generated
"""
import argparse, os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(ROOT)

SETTINGS = {  # name -> (dataset, base config, label file stem)
    'cifar10_sym50': ('cifar10', 'cifar10_90_prer18.yml', 'cifar10_sym50_seed{seed}'),
    'cifar10_sym90': ('cifar10', 'cifar10_90_prer18.yml', 'cifar10_sym90_seed{seed}'),
    'cifar100_sym50': ('cifar100', 'cifar100_90_prer18.yml', 'cifar100_sym50_seed{seed}'),
    'cifar100_sym90': ('cifar100', 'cifar100_90_prer18.yml', 'cifar100_sym90_seed{seed}'),
    'cifar10n_worst': ('cifar10', 'cifar10_90_prer18.yml', 'cifar10n_worst'),
}
METHOD_DEFAULTS = {  # frozen per-method hyperparameters (update after validation tuning)
    'baseline': {},
    'temporal': {'beta': 0.5},                      # frozen 2026-11-26 (C10 sym90 val)
    'dual_signal': {},
    'dual_signal_v2': {},   # variant chosen with --dual_variant (frozen: agree, C10 sym50 val)
    'dual_signal_v3': {},   # variant chosen with --dual_v3_variant
    'weighted_negative': {'tau': 0.8, 'neg_r': 0.5},  # frozen 2026-11-26 (C10 sym90 val)
}
RUN_PREFIX = {'baseline': 'baseline', 'temporal': 'temporal',
              'dual_signal': 'dualsignal', 'dual_signal_v2': 'dualv2', 'dual_signal_v3': 'dualv3', 'weighted_negative': 'weightedneg'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=list(METHOD_DEFAULTS))
    ap.add_argument('--settings', nargs='+', default=list(SETTINGS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--warmup_epochs', type=int, default=20)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--labels_dir', default=os.path.join(PROJECT, 'labels'))
    ap.add_argument('--data_folder', default=os.path.join(PROJECT, 'data'))
    ap.add_argument('--output_root', default=os.path.join(PROJECT, 'runs'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'configs_generated'))
    ap.add_argument('--dual_variant', default=None,
                    help='for method dual_signal_v2: rank_avg | diag_gmm | agree | warm_init')
    ap.add_argument('--dual_v3_variant', default=None, help='for method dual_signal_v3: agree | gmm2d')
    ap.add_argument('--suffix', default='', help='appended to run names, e.g. _smoke')
    ap.add_argument('--extra', nargs='*', default=[], help='key=value overrides (yaml-parsed)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for method in a.methods:
        for setting in a.settings:
            ds, base, stem = SETTINGS[setting]
            for seed in a.seeds:
                with open(os.path.join(ROOT, 'models/tcl/configs', base)) as f:
                    cfg = yaml.safe_load(f)
                label_name = stem.format(seed=seed)
                prefix = RUN_PREFIX[method]
                if method == 'dual_signal_v2':
                    assert a.dual_variant, '--dual_variant is required for dual_signal_v2'
                    prefix = f'dualv2-{a.dual_variant.replace("_", "")}'
                if method == 'dual_signal_v3':
                    assert a.dual_v3_variant, '--dual_v3_variant is required for dual_signal_v3'
                    prefix = f'dualv3-{a.dual_v3_variant}'
                run = f'{prefix}_{setting}_seed{seed}{a.suffix}'
                cfg.update({
                    'dataset': ds,
                    'data_folder': a.data_folder,
                    'label_file': os.path.join(a.labels_dir, 'noise', f'{label_name}.npy'),
                    'split_file': os.path.join(a.labels_dir, 'splits', f'{stem.replace("_seed{seed}", "")}_seed{seed}.npz'),
                    'seed': seed,
                    'run_name': run,
                    'output_root': a.output_root,
                    'epochs': a.epochs,
                    'warmup_epochs': a.warmup_epochs,
                    'num_devices': -1,        # GPU count fixed by torchrun --nproc_per_node
                    'num_workers': a.num_workers,
                    'wandb': False,
                    'method': method,
                })
                cfg.update(METHOD_DEFAULTS[method])
                if method == 'dual_signal_v2':
                    cfg['dual_variant'] = a.dual_variant
                if method == 'dual_signal_v3':
                    cfg['dual_v3_variant'] = a.dual_v3_variant
                for kv in a.extra:
                    k, v = kv.split('=', 1)
                    cfg[k] = yaml.safe_load(v)
                path = os.path.join(a.out, f'{run}.yml')
                with open(path, 'w') as f:
                    yaml.safe_dump(cfg, f, sort_keys=False)
                print(path)


if __name__ == '__main__':
    main()
