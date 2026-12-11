"""Universal-vs-mixture profile analysis on the FINAL CLASH table (paper Table 1: no grid artefacts,
no nested powers, repeats removed). Same solvers as mixture_global_reopt.py (mixture_global.py:
universal_model, best_pair_model, best_greedy_pair_model, per_cluster_model); only the inputs change.

  L[i, j] = -logL_i + codelen_i of function j in cluster i, from the re-run codelen_matches files
            (cols 0, 1: the same per-cluster numbers the final table sums; rerun_nll_from_files.py)
  lib[j]  = aifeyn of function j (one-off function cost)
Standard profiles: per-cluster values from the re-optimisation inputs (universal_inputs.json), with
the ESR-library aifeyn (profile_aifeyn.csv), as in mixture_global_reopt.py.

Sanity check printed per pool: universal M=1 total == best single-function DL_final.

Pools (each -> results_final/universal/<pool>/):
  esr_top20          : top 20 of the paper ranking (as the HSC paper)
  esr_top20_profiles : + the standard profiles
  esr_all            : every function of the paper ranking that has re-run per-cluster values

  python mixture_global_final.py [--assignment entropy|enumerative] [--restarts 20] [--top-n 20]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import global_local_final as G  # noqa: E402
import rerun_nll_from_files as RN  # noqa: E402
import mixture_global_reopt as MR  # noqa: E402

RANK = f'{HERE}/results_final/paper_tables/ranking_no_grid_no_nested_pow.csv'
FULL = f'{HERE}/results_final/final_ranking_all_functions.csv'
OUT = f'{HERE}/results_final/universal'


def esr_records(depth):
    """Paper-ranking rows (DL_final <= depth) with per-cluster -logL and codelen from the re-run files."""
    r = pd.read_csv(RANK)
    r = r[r.DL_final <= depth]
    f = pd.read_csv(FULL, dtype={'rank_original': 'object'})[['function', 'rerun_function', 'rerun_library_string']]
    t = r.merge(f.drop_duplicates('function'), on='function', how='left')
    cache, need, loc = {}, {}, {}
    for x in t[t.source != 'original'].itertuples():
        key = (x.source, int(x.comp))
        if key not in cache:
            cache[key] = G.first_row(f'{G.HERE}/verify_glamdring/{G.RUN_LIB[x.source]}/compl_{key[1]}/all_equations_{key[1]}.txt')
        hit = [cache[key][s] for s in (x.rerun_function, x.rerun_library_string) if isinstance(s, str) and s in cache[key]]
        if hit:
            need.setdefault(key, set()).add(hit[0])
            loc[x.Index] = (key, hit[0])
    nll, cod = {}, {}
    for key, rows in need.items():
        for j, n in enumerate(G.NAMES):
            got = G.read_rows(f'{RN.outdir(key[0], n)}/codelen_matches_comp{key[1]}.dat', rows)
            for row in rows:
                nll.setdefault((key, row), np.zeros(len(G.NAMES)))[j] = got[row][0]
                cod.setdefault((key, row), np.zeros(len(G.NAMES)))[j] = got[row][1]
    recs, bad = [], []
    for i, v in loc.items():
        x = t.loc[i]
        rec = {'fn': x.function, 'comp': int(x.comp), 'is_profile': False, 'status': 'OK',
               'DL_rank': float(x.DL_final), 'ayfeyn': float(x.aifeyn),
               'nll_final_clusters': list(nll[v]), 'codelen_clusters': list(cod[v])}
        tot = nll[v].sum() + cod[v].sum() + x.aifeyn
        if not abs(tot - x.DL_final) < 1e-3:
            bad.append((x['rank'], x.function, tot, x.DL_final))
        recs.append((int(x['rank']), rec))
    recs.sort(key=lambda p: p[0])
    print(f'{len(recs)} ranked functions with per-cluster values (of {len(t)} with DL <= {depth}); '
          f'{len(bad)} whose per-cluster sum differs from DL_final by > 1e-3')
    for b in bad[:10]:
        print('   ', b)
    return [p[1] for p in recs], {p[1]['fn']: p[0] for p in recs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assignment', choices=['entropy', 'enumerative'], default='entropy')
    ap.add_argument('--restarts', type=int, default=20)
    ap.add_argument('--top-n', type=int, default=20)
    ap.add_argument('--depth', type=float, default=181.0, help='DL_final cut for the esr_all pool')
    a = ap.parse_args()
    funcs, ranks = esr_records(a.depth)
    profs = [p for p in json.load(open(MR.INPUTS_JSON))['profiles'] if p['status'] == 'OK']
    # profile DL_rank with the ESR-library aifeyn, so the M=1 sanity check compares like with like
    pa = pd.read_csv(os.path.join(HERE, 'results_sqrt_grid', 'reoptimised', 'profile_aifeyn.csv'))
    pa = dict(zip(pa.profile, pa.aifeyn_esr))
    for p in profs:
        p['DL_rank'] = sum(p['nll_final_clusters']) + sum(p['codelen_clusters']) + pa.get(p['profile'], p['ayfeyn'])
    clusters = G.NAMES
    out = Path(OUT)
    pools = {'esr_top20': funcs[:a.top_n],
             'esr_top20_profiles': funcs[:a.top_n] + sorted(profs, key=lambda r: r['DL_rank']),
             'esr_all': funcs}
    for name, recs in pools.items():
        MR.RECORDS = {'functions': [r for r in recs if not r.get('is_profile')],
                      'profiles': [r for r in recs if r.get('is_profile')]}
        recs = [r for r in recs if all(np.isfinite(r['nll_final_clusters'])) and all(np.isfinite(r['codelen_clusters']))]
        MR.run(name, recs, clusters, a.assignment, a.restarts, out)
    with open(out / 'paper_ranks.json', 'w') as f:
        json.dump(ranks, f, indent=0)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
