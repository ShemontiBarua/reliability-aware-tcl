"""[AML project] Create all shared label files and splits ONCE. Every method reuses them.

Outputs (under --out):
  noise/{dataset}_sym{rate}_seed{s}.npy   50,000 noisy labels (symmetric, same algorithm as
                                          models/tcl/data/create_noise.py: the random class may
                                          equal the true class, so actual rate < nominal)
  noise/cifar10n_worst.npy                CIFAR-10N 'worse_label' (real human noise)
  splits/{label_name}_seed{s}.npz         'train' (45,000) / 'val' (5,000) indices,
                                          stratified on the NOISY labels (clean labels unused)
  label_summary.json                      nominal vs actual noise for every file
"""
import argparse, json, os
import numpy as np
import torch
import torchvision


def random_in_noise(targets, noise_ratio, seed):
    """Copy of create_noise.random_in_noise with an explicit seed."""
    rng_state = np.random.get_state()
    np.random.seed(seed)
    targets = np.copy(np.array(targets))
    num_classes = len(np.unique(targets))
    indices = np.random.permutation(len(targets))
    for i, idx in enumerate(indices):
        if i < noise_ratio * len(targets):
            targets[idx] = np.random.randint(num_classes, dtype=np.int32)
    np.random.set_state(rng_state)
    return np.asarray(targets, dtype=np.int32)


def stratified_split(noisy, n_val, seed):
    rng = np.random.RandomState(1000 + seed)
    classes = np.unique(noisy)
    per_class = n_val // len(classes)
    val = []
    for c in classes:
        idx = np.where(noisy == c)[0]
        val.append(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
    val = np.sort(np.concatenate(val))
    if len(val) < n_val:  # top up if some noisy class is too small (does not happen on CIFAR)
        rest = np.setdiff1d(np.arange(len(noisy)), val)
        val = np.sort(np.concatenate([val, rng.choice(rest, n_val - len(val), replace=False)]))
    train = np.setdiff1d(np.arange(len(noisy)), val)
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_folder', required=True)
    ap.add_argument('--cifar10n', required=True, help='path to CIFAR-10_human.pt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--rates', type=float, nargs='+', default=[0.5, 0.9])
    ap.add_argument('--n_val', type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/noise', exist_ok=True)
    os.makedirs(f'{a.out}/splits', exist_ok=True)

    clean = {
        'cifar10': np.asarray(torchvision.datasets.CIFAR10(a.data_folder, train=True).targets),
        'cifar100': np.asarray(torchvision.datasets.CIFAR100(a.data_folder, train=True).targets),
    }
    summary = {}

    def record(name, noisy, cl, nominal, seeds):
        np.save(f'{a.out}/noise/{name}.npy', noisy)
        info = {'nominal': nominal, 'actual_all50k': float((noisy != cl).mean()), 'splits': {}}
        for s in seeds:
            tr, va = stratified_split(noisy, a.n_val, s)
            assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(noisy)
            split_name = name if name.endswith(f'_seed{s}') else f'{name}_seed{s}'
            np.savez(f'{a.out}/splits/{split_name}.npz', train=tr, val=va)
            info['splits'][s] = {'n_train': int(len(tr)), 'n_val': int(len(va)),
                                 'actual_train': float((noisy[tr] != cl[tr]).mean()),
                                 'actual_val': float((noisy[va] != cl[va]).mean())}
        summary[name] = info
        print(name, json.dumps(info))

    for ds in ['cifar10', 'cifar100']:
        for r in a.rates:
            for s in a.seeds:
                noisy = random_in_noise(clean[ds], r, seed=s)
                record(f'{ds}_sym{int(r * 100)}_seed{s}', noisy, clean[ds], r, [s])

    h = torch.load(a.cifar10n)
    worst = np.asarray(h['worse_label'], dtype=np.int32)
    assert (np.asarray(h['clean_label']) == clean['cifar10']).all(), 'CIFAR-10N order mismatch'
    record('cifar10n_worst', worst, clean['cifar10'], 'human-worst', a.seeds)

    with open(f'{a.out}/label_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
