"""Combined CLASH data file + covariance for the global/local code (fit_mixed_params*.py).

The global/local code reads ONE data file (line 0: R, line 1: ESD, line 2: "divider" = 1 at
the first point of each cluster, 0 elsewhere) and ONE covariance matrix, and cuts both into
clusters with the divider. Data block i and covariance block i must therefore be the same
cluster.

  python make_combined_clash_data.py --check DATA.txt COV.npy   # verify any pair
  python make_combined_clash_data.py [--out DIR]           # write a correct pair

The pair written here takes each cluster's data and covariance from the per-cluster files
used for every CLASH ESR fit (<name>_ESD.txt, <name>_cov_matrix.npy, NaNs dropped as
WLLikelihood does), in cluster_names.txt order, block diagonal (the per-cluster fits and
the global/local code both use only the diagonal blocks).
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'CLASH_fixed_cosmo')


def per_cluster(data_dir):
    names = open(f'{data_dir}/cluster_names.txt').read().split()
    out = []
    for n in names:
        lines = open(f'{data_dir}/{n}_ESD.txt').readlines()
        x = np.array(lines[0].split(), float)
        y = np.array(lines[1].split(), float)
        C = np.load(f'{data_dir}/{n}_cov_matrix.npy')
        ok = ~np.isnan(y)
        out.append((n, x[ok], y[ok], C))
    return out


def check(data_file, cov_file, data_dir):
    lines = open(data_file).readlines()
    x, y, div = (np.array(lines[i].split(), float) for i in range(3))
    C = np.load(cov_file)
    st = list(np.where(div)[0]) + [len(x)]
    n_bad = 0
    for k, (a, b) in enumerate(zip(st[:-1], st[1:])):
        match = [c for c in per_cluster(data_dir) if len(c[2]) == b - a and np.allclose(c[2], y[a:b])
                 and np.allclose(c[1], x[a:b])]
        if not match:
            print(f'block {k:2d}: data matches NO cluster')
            n_bad += 1
            continue
        n, _, _, Cc = match[0]
        ok = Cc.shape == (b - a, b - a) and np.allclose(C[a:b, a:b], Cc, rtol=1e-10, atol=0)
        n_bad += not ok
        print(f'block {k:2d}: data = {n:10s}  covariance {"OK" if ok else "WRONG (not this cluster)"}')
    print(f'{len(st) - 1} clusters, {n_bad} wrong' + ('' if n_bad else ' -> pair is consistent'))
    return n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', nargs=2, metavar=('DATA', 'COV'))
    ap.add_argument('--data-dir', default=DATA)
    ap.add_argument('--out', default=os.path.join(HERE, 'esr', 'data'))
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check(*a.check, a.data_dir) > 0)
    cl = per_cluster(a.data_dir)
    x = np.concatenate([c[1] for c in cl])
    y = np.concatenate([c[2] for c in cl])
    div = np.concatenate([np.r_[1.0, np.zeros(len(c[1]) - 1)] for c in cl])
    from scipy.linalg import block_diag
    C = block_diag(*[c[3] for c in cl])
    os.makedirs(a.out, exist_ok=True)
    df, cf = f'{a.out}/all_clash_esd.txt', f'{a.out}/all_clash_cov_matrix.npy'
    for f in (df, cf):
        if os.path.exists(f):
            raise SystemExit(f'{f} exists - not overwriting')
    with open(df, 'w') as f:
        for row in (x, y, div):
            f.write(' '.join(repr(float(v)) for v in row) + '\n')
    np.save(cf, C)
    print(f'wrote {df} and {cf}: {len(cl)} clusters, {len(x)} points ({", ".join(c[0] for c in cl)})')
    check(df, cf, a.data_dir)


if __name__ == '__main__':
    main()
