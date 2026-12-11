"""CLASH ranking from the original cluster ESR runs only (no local re-optimisation).

Same algorithm as:
  combine_DL_galaxies.py  (per comp): sum -logL and codelen of codelen_matches_compN.dat over
      the 20 clusters (row by row = all_equations), DL = -logL + codelen + aifeyn, keep for each
      unique function the variant with the lowest DL (the unique-equation string wins ties),
      sort by DL -> final_N.dat (';' separated, same columns) + pretty_all_clusters_compN.txt
      (top 200, same PrettyTable columns).
  convert_table_to_txt.py (all comps): concatenate comps, drop duplicates, re-rank by DL.
      Duplicates = same -logL to 2 decimals (sort by DL, keep the first), as in convert_table_to_txt.py.
Differences: the 835 MB comp-10 files are streamed with pandas instead of np.genfromtxt;
mean/std of a0, a1 over clusters are computed from running sums (same numbers).

  python build_original_glamdring_ranking.py [--comps 1-10] [--out results_original_glamdring]
Inputs : verify_screen_glamdring/output/output_WL_<cluster>/codelen_matches_compN.dat
         esr/function_library/core_maths/compl_N/{unique,all}_equations_N.txt, aifeyn_N.txt
Outputs: <out>/final_N.dat, <out>/pretty_all_clusters_compN.txt,
         <out>/ranking_all_comps_dedup.{csv,txt}, <out>/best300_functions.txt
"""
import argparse
import csv
import os

import numpy as np
import pandas as pd
from prettytable import PrettyTable

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIRS = f'{HERE}/verify_screen_glamdring/output'
LIB = f'{HERE}/../esr/function_library/core_maths'
NAMES = ['a209', 'a2261', 'a383', 'a611', 'macsj0329', 'macsj0416', 'macsj0429', 'macsj0647',
         'macsj0717', 'macsj0744', 'macsj1115', 'macsj1149', 'macsj1206', 'macsj1720', 'macsj1931',
         'ms2137', 'rxj1347', 'rxj1532', 'rxj2129', 'rxj2248']


def read_cluster(path, n_rows):
    """columns 0 (-logL), 1 (codelen), 2 (unique index), 3, 4 (a0, a1) of codelen_matches."""
    parts = []
    for ch in pd.read_csv(path, sep=r'\s+', header=None, usecols=[0, 1, 2, 3, 4],
                          dtype=np.float64, chunksize=500_000, engine='c'):
        parts.append(ch.to_numpy())
    a = np.vstack(parts)
    if len(a) != n_rows:
        raise SystemExit(f'{path}: {len(a)} rows, all_equations has {n_rows}')
    return a


def one_comp(comp, out):
    d = f'{LIB}/compl_{comp}'
    unique = open(f'{d}/unique_equations_{comp}.txt').read().splitlines()
    alleq = open(f'{d}/all_equations_{comp}.txt').read().splitlines()
    aifeyn = np.atleast_1d(np.genfromtxt(f'{d}/aifeyn_{comp}.txt'))
    n = len(alleq)
    nll = np.zeros(n); cl = np.zeros(n)
    s0 = np.zeros(n); s1 = np.zeros(n); q0 = np.zeros(n); q1 = np.zeros(n)
    index = None
    for name in NAMES:
        a = read_cluster(f'{OUT_DIRS}/output_WL_{name}/codelen_matches_comp{comp}.dat', n)
        if index is None:
            index = a[:, 2].astype(int)
        elif np.any(a[:, 2].astype(int) != index):
            raise SystemExit(f'comp {comp} {name}: unique-index column differs from {NAMES[0]}')
        nll += a[:, 0]; cl += a[:, 1]
        s0 += a[:, 3]; s1 += a[:, 4]; q0 += a[:, 3] ** 2; q1 += a[:, 4] ** 2
        print(f'  comp {comp}: {name} read', flush=True)
    k = len(NAMES)
    m0, m1 = s0 / k, s1 / k
    sd0 = np.sqrt(np.maximum(q0 / k - m0 ** 2, 0)); sd1 = np.sqrt(np.maximum(q1 / k - m1 ** 2, 0))
    DL = nll + cl + aifeyn

    # find_lowest_DL: per unique index the lowest-DL variant; the unique string wins ties
    df = pd.DataFrame(dict(idx=index, DL=DL, row=np.arange(n)))
    df['is_unique'] = [alleq[r] == unique[i] if 0 <= i < len(unique) else False
                       for r, i in zip(df.row, df.idx)]
    df = df[np.isfinite(df.DL) | df.DL.isna()]
    df = df.dropna(subset=['DL'])
    df = df.sort_values(['idx', 'DL', 'is_unique'], ascending=[True, True, False])
    best = df.drop_duplicates('idx', keep='first').sort_values('DL', kind='stable')

    rows = []
    for rank, r in enumerate(best.row.to_numpy()):
        rows.append([rank, alleq[r], DL[r], nll[r], nll[r], cl[r], aifeyn[r], '--',
                     m0[r], sd0[r], m1[r], sd1[r], '--'])
    with open(f'{out}/final_{comp}.dat', 'w', newline='') as f:
        csv.writer(f, delimiter=';').writerows(rows)
    pt = PrettyTable()
    pt.field_names = ["#", "Function", "L(D)", "-logL", "Codelen", "AIFeyn", "Katz",
                      "Mean a0", "Std a0", "Mean a1", "Std a1", "Divergence"]
    for r in rows[:200]:
        if r[3] != 0:
            pt.add_row([r[0], r[1], '%.2f' % r[2], '%.2f' % r[3], '%.2f' % r[5], '%.2e' % r[6], '--',
                        ' %.2e' % r[8], '%.2e' % r[9], '%.2e' % r[10], '%.2e' % r[11], '--'])
    with open(f'{out}/pretty_all_clusters_comp{comp}.txt', 'w') as f:
        f.write(str(pt))
    print(f'comp {comp}: {len(unique)} unique, {len(rows)} with finite DL; best {rows[0][1]} {rows[0][2]:.2f}',
          flush=True)


def combine(comps, out):
    frames = []
    for c in comps:
        f = pd.read_csv(f'{out}/final_{c}.dat', sep=';', header=None,
                        usecols=[1, 2, 3, 5, 6], names=None)
        f.columns = ['function', 'DL', 'negloglike', 'codelen', 'aifeyn']
        f['comp'] = c
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df[np.isfinite(df.DL)]
    n_all = len(df)
    df['nll_round'] = df.negloglike.round(2)
    df = df.sort_values(['DL', 'comp', 'function']).drop_duplicates('nll_round', keep='first')
    df = df.reset_index(drop=True)
    df.insert(0, 'rank', np.arange(len(df)))
    df.drop(columns='nll_round').to_csv(f'{out}/ranking_all_comps_dedup.csv', index=False)
    pt = PrettyTable()
    pt.field_names = ['Rank', 'Function', 'DL', '-logL', 'Codelen', 'AIFeyn', 'comp']
    for r in df.head(1000).itertuples():
        pt.add_row([r.rank, r.function, f'{r.DL:.2f}', f'{r.negloglike:.2f}', f'{r.codelen:.2f}',
                    f'{r.aifeyn:.2f}', r.comp])
    with open(f'{out}/ranking_all_comps_dedup.txt', 'w') as f:
        f.write(str(pt))
    with open(f'{out}/best300_functions.txt', 'w') as f:
        f.write('# rank  DL  comp  function   (original cluster ESR runs, all 20 clusters, '
                'duplicates = same -logL to 2 d.p.)\n')
        for r in df.head(300).itertuples():
            f.write(f'{r.rank}\t{r.DL:.2f}\t{r.comp}\t{r.function}\n')
    print(f'all comps: {n_all} functions, {len(df)} after removing same -logL duplicates; '
          f'#299 DL {df.DL.iloc[299]:.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comps', default='1-10')
    ap.add_argument('--out', default=f'{HERE}/results_original_glamdring')
    ap.add_argument('--combine-only', action='store_true')
    a = ap.parse_args()
    lo, hi = map(int, a.comps.split('-'))
    comps = list(range(lo, hi + 1))
    os.makedirs(a.out, exist_ok=True)
    if not a.combine_only:
        for c in comps:
            if os.path.exists(f'{a.out}/final_{c}.dat'):
                print(f'comp {c}: final_{c}.dat exists, skipping')
                continue
            one_comp(c, a.out)
    combine(comps, a.out)


if __name__ == '__main__':
    main()
