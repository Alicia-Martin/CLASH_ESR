"""best50.txt: the best 50 functions over all complexities as a pretty table, in the style of
results_sqrt_grid/pretty_all_clusters_comp*.txt, from the re-optimised overnight results.
Usage:  python write_best50_txt.py [--n 50]
"""
import argparse
import math
import os
import sys

import numpy as np
from prettytable import PrettyTable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def e(v):
    return f'{v:.2e}' if math.isfinite(v) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=50)
    a = ap.parse_args()
    ranked = sorted(overnight.all_final().values(), key=lambda r: r['DL_rank'])
    katz = {}
    for comp in overnight.COMPS:
        for line in open(f'{HERE}/results_sqrt_grid/final_{comp}.dat'):
            s = line.rstrip('\n').split(';')
            if len(s) == 13:
                katz.setdefault((comp, s[1]), s[7])
    seen = {}
    t = PrettyTable()
    t.field_names = ['#', 'Function', 'Comp', 'L(D)', '-logL', 'Codelen', 'AIFeyn', 'Katz', 'Mean a0', 'Std a0',
                     'Mean a1', 'Std a1', 'Status', 'Same fit as #']
    for i, r in enumerate(ranked[:a.n]):
        key = tuple(np.round(r['nll_final_clusters'], 2)) + (round(r['codelen_final'], 1),)
        same = seen.get(key, '')
        seen.setdefault(key, i)
        P = np.array([list(p) + [0.0] * (4 - len(p)) for p in r['params']], dtype=float)
        try:
            kz = f"{float(katz.get((r['comp'], r['fn']), 'nan')):.2e}"
        except ValueError:
            kz = '--'
        t.add_row([i, r['fn'], r['comp'], f"{r['DL_rank']:.2f}", f"{r['nll_final']:.2f}", f"{r['codelen_final']:.2f}",
                   f"{r['ayfeyn']:.2e}", kz, e(P[:, 0].mean()), e(P[:, 0].std()), e(P[:, 1].mean()),
                   e(P[:, 1].std()), r['status'], same])
    hdr = (f'Best {a.n} functions over all complexities (CLASH, sqrt-grid run), re-optimised.\n'
           'L(D) = -logL + Codelen + AIFeyn at the best (converged) fit: -logL at N=5000 (validity-checked),\n'
           'Codelen recomputed (codelen_lite, with snapping). Status OK = adaptive quadrature agrees with the\n'
           'fixed-grid -logL. Mean/Std of a0, a1 over the 20 clusters. "Same fit as #" = algebraic rewrite\n'
           'with identical per-cluster fit and codelen to that row.\n\n')
    for d in (overnight.TABLES, overnight.MIRROR):
        with open(f'{d}/best{a.n}.txt', 'w') as f:
            f.write(hdr + t.get_string() + '\n')
    print(f'-> {overnight.MIRROR}/best{a.n}.txt')


if __name__ == '__main__':
    main()
