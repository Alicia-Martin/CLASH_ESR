"""Global/local candidates for the FINAL CLASH table (results_final/final_ranking_all_functions.csv),
using get_global_local.find_globalisable_functions unchanged.

Inputs that get_global_local.py normally reads from params_comp*.pkl are built here from ESR's own
output files (codelen_matches_compN.dat: cols 3-6 = a0..a3, cols 7-10 = their Deltas):
  re-run functions (source = verify_*): output_<run>_<cluster>_log/ of that run, row of the function
      in the run's library all_equations (table string, else the library string)
  other functions (source = original): the original cluster run, verify_screen_glamdring/output/
      output_WL_<cluster>/, row of the function in core_maths all_equations
DL = DL_final of the table. Rows used: the ranked rows only (duplicates = same -logL removed;
DUPLICATE/COVERED rows are represented by the re-run function). ref_idx=5, max_combination_size=4, as in get_global_local.main.

  python global_local_final.py
Writes results_final/global_local/global_local_funcs_duplicate.txt (func|[param indices]|comp, the
same format as get_global_local.py) and global_local_candidates.csv (with delta_difference, DL, ranks).
"""
import csv
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ESR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ESR)
import get_global_local as ggl  # noqa: E402

D = f'{HERE}/verify_screen_glamdring'
LIB = f'{ESR}/esr/function_library/core_maths'
OUT = f'{HERE}/results_final/global_local'
WORK = os.path.expanduser('~/clash_overnight/global_local_final')
NAMES = open(f'{HERE}/cluster_names.txt').read().splitlines()
RUN_LIB = {'verify_top300': 'lib_top300', 'verify_original_missing': 'lib_original_missing',
           'verify_top300_last8': 'lib_top300_last8', 'verify_window_optimiser': 'lib_window_optimiser',
           'verify_top300_nll_missing': 'lib_top300_nll_missing'}


def first_row(path):
    row = {}
    for r, s in enumerate(open(path).read().splitlines()):
        row.setdefault(s, r)
    return row


def read_rows(path, need, tries=5):
    """{row: cols 0..10} for the requested rows (streamed); retries read timeouts."""
    for t in range(tries):
        try:
            return _read_rows(path, need)
        except (TimeoutError, OSError) as e:
            print(f'  {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}: {e}, retry {t + 1}', flush=True)
    return _read_rows(path, need)


def _read_rows(path, need):
    got, start = {}, 0
    for ch in pd.read_csv(path, sep=r'\s+', header=None, usecols=list(range(11)), dtype=np.float64,
                          chunksize=500_000):
        a = ch.to_numpy()
        for r in need:
            if start <= r < start + len(a):
                got[r] = a[r - start]
        start += len(a)
    return got


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    t = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv')
    t = t[t.rank_final.notna()].reset_index(drop=True)      # ranked rows: no duplicates (same -logL), no DUPLICATE/COVERED
    print(f'{len(t)} ranked functions', flush=True)

    # where each function's per-cluster fit lives: (output dir pattern, comp, row)
    sel = {}
    for run, lib in RUN_LIB.items():
        for r in csv.DictReader(open(f'{HERE}/verify_glamdring/{lib}/selection.csv')):
            sel[(run, r['function'], int(r['comp']))] = r['library_string']
    loc = []
    rows_cache = {}
    for r in t.itertuples():
        c = int(r.comp)
        if r.source == 'original':
            key = ('original', c)
            if key not in rows_cache:
                rows_cache[key] = first_row(f'{LIB}/compl_{c}/all_equations_{c}.txt')
            row = rows_cache[key].get(r.function)
        else:
            key = (r.source, c)
            if key not in rows_cache:
                rows_cache[key] = first_row(f'{HERE}/verify_glamdring/{RUN_LIB[r.source]}/compl_{c}/all_equations_{c}.txt')
            row = rows_cache[key].get(r.rerun_function)
            if row is None:
                row = rows_cache[key].get(r.rerun_library_string)
        if row is None:
            raise SystemExit(f'no output row for {r.function} (comp {c}, {r.source})')
        loc.append((r.source, c, row))

    need = defaultdict(set)
    for src, c, row in loc:
        need[(src, c)].add(row)
    F, C = len(t), len(NAMES)
    P = np.zeros((4, F, C)); Dl = np.zeros((4, F, C))
    for (src, c), rows in sorted(need.items()):
        idx = [i for i, l in enumerate(loc) if l[0] == src and l[1] == c]
        for ci, name in enumerate(NAMES):
            d = f'{D}/output/output_WL_{name}' if src == 'original' else f'{D}/output_{src}_{name}_log'
            if not os.path.isdir(d) and os.path.isdir(os.path.expanduser(f'~/.Trash/{os.path.basename(d)}')):
                d = os.path.expanduser(f'~/.Trash/{os.path.basename(d)}')     # window optimiser outputs: restore from the Trash
            got = read_rows(f'{d}/codelen_matches_comp{c}.dat', rows)
            for i in idx:
                v = got[loc[i][2]]
                P[:, i, ci] = v[3:7]
                Dl[:, i, ci] = v[7:11]
        print(f'  {src} comp {c}: {len(idx)} functions read', flush=True)

    # the fitted string (the re-run library's spelling for re-run functions): parameter indices refer to it
    t['fit_function'] = [rf if s != 'original' and isinstance(rf, str) and rf else f
                         for f, rf, s in zip(t.function, t.rerun_function, t.source)]
    df = pd.DataFrame(dict(Function=t.fit_function.astype(str), DL=t.DL_final.astype(float), comp=t.comp.astype(int)))
    cands, _ = ggl.find_globalisable_functions(df, *P, *Dl, outdir=WORK, ref_idx=5, max_combination_size=4)
    shutil.copy(f'{WORK}/global_local_funcs_duplicate.txt', f'{OUT}/global_local_funcs_duplicate.txt')

    info = {(f, int(c)): r for f, c, r in zip(t.fit_function, t.comp, t.itertuples())}
    with open(f'{OUT}/global_local_candidates.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['delta_difference', 'function', 'global_param_indices', 'comp', 'rank_final', 'rank_original',
                     'DL_final', 'status', 'source', 'function_in_table'])
        for dd, f, idxs, c in cands:
            r = info[(f, c)]
            w.writerow([f'{dd:.4f}', f, idxs, c, r.rank_final, r.rank_original, f'{r.DL_final:.4f}', r.status,
                        r.source, r.function])
    n_fn = len({(f, c) for _, f, _, c in cands})
    print(f'{len(cands)} global/local combinations from {n_fn} functions')
    print(f'-> {OUT}/global_local_funcs_duplicate.txt and global_local_candidates.csv')


if __name__ == '__main__':
    main()
