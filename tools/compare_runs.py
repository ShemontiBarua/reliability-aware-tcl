"""[AML project] Compare two runs made with debug_trace: true (equivalence checks).

Usage: python tools/compare_runs.py <run_dir_A> <run_dir_B>
Reports, for the per-iteration losses and for w_i after every refresh:
  bit-identical? / max absolute difference / first iteration that differs.
"""
import glob, os, sys
import numpy as np


def load_losses(d):
    rows = np.loadtxt(os.path.join(d, 'loss_trace.txt'))
    return rows[:, 0].astype(int), rows[:, 1:]


def main(a, b):
    names = ['contrastive', 'cls1', 'cls2', 'ent', 'ne', 'align', 'total']
    ia, la = load_losses(a)
    ib, lb = load_losses(b)
    n = min(len(ia), len(ib))
    assert (ia[:n] == ib[:n]).all(), 'iteration numbers differ'
    print(f'losses: {n} iterations compared (A has {len(ia)}, B has {len(ib)})')
    diff = np.abs(la[:n] - lb[:n])
    for j, name in enumerate(names):
        nz = np.nonzero(diff[:, j])[0]
        first = int(ia[nz[0]]) if len(nz) else None
        print(f'  {name:12s} identical={len(nz) == 0}  max|diff|={diff[:, j].max():.3e}  first differing iter={first}')

    print('w_i after each refresh:')
    for fa in sorted(glob.glob(os.path.join(a, 'w_trace', '*.npy'))):
        fb = os.path.join(b, 'w_trace', os.path.basename(fa))
        if not os.path.exists(fb):
            print(f'  {os.path.basename(fa)}: missing in B')
            continue
        wa, wb = np.load(fa), np.load(fb)
        print(f'  {os.path.basename(fa)}: identical={np.array_equal(wa, wb)}  max|diff|={np.abs(wa - wb).max():.3e}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
