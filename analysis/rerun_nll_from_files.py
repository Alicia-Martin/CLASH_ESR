"""True -logL of every re-run function of the final table: sum over clusters of column 0 of the re-run's
ESR output (codelen_matches_comp<c>.dat) at the function's row of the run's library -- the -logL inside
DL_final. build_final_results.py derived -logL as DL_final - codelen - aifeyn with the TABLE row's aifeyn,
which is wrong when the re-run's library string has a different aifeyn (e.g. a2*(a0 - pow(Abs(a1),x))/x,
comp 10: 68.12 in the table, 71.55 in the files = the same fit as #0).

  python rerun_nll_from_files.py      -> results_final/rerun_nll_from_files.csv
"""
import csv
import math
import os

import pandas as pd

import global_local_final as G

TRASH = os.path.expanduser('~/.Trash')


def outdir(src, name):
    d = f'{G.D}/output_{src}_{name}_log'
    t = f'{TRASH}/{os.path.basename(d)}'
    return t if not os.path.isdir(d) and os.path.isdir(t) else d


def sums(items):
    """items: [(source, comp, rerun_function, rerun_library_string)] -> {item: (-logL, codelen, fitted string)},
    summed over clusters (cols 0 and 1 of codelen_matches_comp<c>.dat at the function's library row)."""
    cache, need, loc = {}, {}, {}
    for it in items:
        src, c, fn, lib = it
        key = (src, int(c))
        if key not in cache:
            cache[key] = G.first_row(f'{G.HERE}/verify_glamdring/{G.RUN_LIB[src]}/compl_{c}/all_equations_{c}.txt')
        s, row = next((s, cache[key][s]) for s in (fn, lib) if isinstance(s, str) and s in cache[key])
        need.setdefault(key, set()).add(row)
        loc[it] = (key, row, s)
    tot = {}
    for (src, c), rows in sorted(need.items()):
        for n in G.NAMES:
            got = G.read_rows(f'{outdir(src, n)}/codelen_matches_comp{c}.dat', rows)
            for row in rows:
                a, b = tot.get((src, c, row), (0.0, 0.0))
                tot[(src, c, row)] = (a + got[row][0], b + got[row][1])
    return {it: tot[(k[0], k[1], row)] + (s,) for it, (k, row, s) in loc.items()}


def main():
    t = pd.read_csv(f'{G.HERE}/results_final/final_ranking_all_functions.csv')
    t = t[(t.source != 'original') & t.status.isin(['OK', 'GRID', 'REPRO']) & t.DL_final.notna()]
    cache, need, loc = {}, {}, []
    for r in t.itertuples():
        c = int(r.comp)
        key = (r.source, c)
        if key not in cache:
            cache[key] = G.first_row(f'{G.HERE}/verify_glamdring/{G.RUN_LIB[r.source]}/compl_{c}/all_equations_{c}.txt')
        s, row = next((s, cache[key][s]) for s in (r.rerun_function, r.rerun_library_string)
                      if isinstance(s, str) and s in cache[key])
        need.setdefault(key, set()).add(row)
        loc.append((r, key, row, s))
    nll = {}
    for (src, c), rows in sorted(need.items()):
        tot = {row: 0.0 for row in rows}
        for n in G.NAMES:
            got = G.read_rows(f'{outdir(src, n)}/codelen_matches_comp{c}.dat', rows)
            for row in rows:
                tot[row] += got[row][0]
        for row in rows:
            nll[(src, c, row)] = tot[row]
        print(f'  {src} comp {c}: {len(rows)}', flush=True)
    with open(f'{G.HERE}/results_final/rerun_nll_from_files.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['comp', 'function', 'source', 'fitted_string', 'DL_final', 'codelen', 'aifeyn_table',
                    'negloglike_table', 'negloglike_files', 'aifeyn_implied'])
        nbad = 0
        for r, key, row, s in loc:
            v = nll[(key[0], key[1], row)]
            ay = r.DL_final - r.codelen - v if math.isfinite(r.codelen) else math.nan
            w.writerow([r.comp, r.function, r.source, s, r.DL_final, r.codelen, r.aifeyn, r.negloglike, v, ay])
            if not (abs(v - r.negloglike) < 0.01):
                nbad += 1
                print(f'  #{r.rank_final}  c{r.comp} table {r.negloglike:9.3f} files {v:9.3f}  {r.status:5s} {r.function}')
    print(f'{nbad} of {len(loc)} re-run rows: table -logL differs from the files by > 0.01')


if __name__ == '__main__':
    main()
