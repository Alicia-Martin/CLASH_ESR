"""Inputs for the CLASH mass calculation from the FINAL results (results_final/final_ranking_all_functions.csv),
in the format of make_mass_inputs.py, for calculate_M200_best_funcs_final.py.

Functions: the ranked rows (duplicates = same -logL removed) with status OK or original (GRID/REPRO-flagged
rows are left out, as make_mass_inputs.py left out GRID-ART: their likelihood is a grid artefact), within
--max-ddl nats of the best (Prel beyond 20 nats < 2e-9: the 99.99% mixture is unchanged).
Per-cluster params and Delta: the cluster ESR output of the run that gave the function its DL_final
(codelen_matches_comp<c>.dat: col 0 = -logL of the cluster, cols 3-6 = a0..a3, cols 7-10 = Delta), at the
row of the function in that run's library (global_local_final.py's lookup). The function string written
is the library string of that row, so the params refer to it.
NFW: masses/inputs/nfw_converged_params.csv of the previous inputs is copied (the NFW masses do not
depend on the ESR ranking; the per-cluster data were always correctly paired).

  python make_mass_inputs_final.py [--max-ddl 20]
Writes results_final/masses/inputs/{final_combined.txt, all_params_combined.csv, nfw_converged_params.csv}
"""
import argparse
import csv
import os
import shutil

import numpy as np
import pandas as pd

import global_local_final as G
import rerun_nll_from_files as RN

HERE = G.HERE
OUT = f'{HERE}/results_final/masses/inputs'
OLD_IN = f'{HERE}/results_sqrt_grid/reoptimised/masses/inputs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-ddl', type=float, default=20.0)
    ap.add_argument('--keep-repeats', dest='drop_repeats', action='store_false',
                    help='keep reparametrisations / same-fit repeats (default: drop them)')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv')
    t = t[t.rank_final.notna() & t.status.isin(['OK', 'original'])].sort_values('DL_final')
    # drop repeats (reparametrisations / same -logL in all 20 clusters) as in the paper
    # table (paper_rankings.py, version no_grid), so the mixture counts each distinct fit once
    rep = f'{HERE}/results_final/paper_tables/repeats_no_grid.csv'
    if a.drop_repeats and os.path.exists(rep):
        rr = pd.read_csv(rep)
        rr = rr[rr.function != rr.repeat_of]
        drop = set(zip(rr.function, rr.comp.astype(int)))
        n0 = len(t)
        t = t[[(f, int(c)) not in drop for f, c in zip(t.function, t.comp)]]
        print(f'dropped {n0 - len(t)} repeats ({rep})')
    t = t[t.DL_final - t.DL_final.iloc[0] <= a.max_ddl].reset_index(drop=True)

    cache, rows = {}, []
    for r in t.itertuples():
        c = int(r.comp)
        if r.source == 'original':
            key, path, cands = ('original', c), f'{G.LIB}/compl_{c}/all_equations_{c}.txt', [r.function]
            d = lambda n: f'{G.D}/output/output_WL_{n}'  # noqa: E731
        else:
            key = (r.source, c)
            path = f'{HERE}/verify_glamdring/{G.RUN_LIB[r.source]}/compl_{c}/all_equations_{c}.txt'
            cands = [r.rerun_function, r.rerun_library_string]
            d = (lambda s: lambda n: RN.outdir(s, n))(r.source)     # (Trash fallback)
        if key not in cache:
            cache[key] = G.first_row(path)
        fit_fn, row = next((s, cache[key][s]) for s in cands if isinstance(s, str) and s in cache[key])
        P = np.zeros((len(G.NAMES), 4)); Dl = np.zeros((len(G.NAMES), 4)); nll = 0.0
        for ci, n in enumerate(G.NAMES):
            v = G.read_rows(f'{d(n)}/codelen_matches_comp{c}.dat', {row})[row]
            nll += v[0]
            P[ci], Dl[ci] = v[3:7], v[7:11]
        rows.append(dict(fn=fit_fn, fn_table=r.function, DL=r.DL_final, nll=r.negloglike, codelen=r.codelen,
                         ay=r.aifeyn, P=P, D=Dl, nll_files=nll, status=r.status, comp=c))
        print(f'  {r.DL_final:8.2f} {r.status:8s} c{c:2d} -logL table {r.negloglike:8.2f} files {nll:8.2f}  {fit_fn}',
              flush=True)

    w = np.exp(-(np.array([r['DL'] for r in rows]) - rows[0]['DL']))
    w /= w.sum()
    with open(f'{OUT}/final_combined.txt', 'w') as f:
        f.write('Rank | Function | DL | Prel | negloglike | codelen | ayfeyn | katz\n')
        f.write('-' * 80 + '\n')
        for i, (r, p) in enumerate(zip(rows, w), 1):
            f.write(f"{i} | {r['fn']} | {r['DL']:.6f} | {p:.6e} | {r['nll']:.6f} | {r['codelen']:.6f} | "
                    f"{r['ay']:.6f} | nan\n")
    with open(f'{OUT}/all_params_combined.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['Rank', 'Function', 'ClusterIndex'] + [f'a{j}' for j in range(4)] + [f'd{j}' for j in range(4)])
        for i, r in enumerate(rows, 1):
            for c in range(len(G.NAMES)):
                wr.writerow([i, r['fn'], c] + [repr(float(v)) for v in r['P'][c]] + [repr(float(v)) for v in r['D'][c]])
    with open(f'{OUT}/functions_used.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['rank', 'function_fitted', 'function_in_table', 'comp', 'DL', 'Prel', 'status',
                     'negloglike_table', 'negloglike_output_files'])
        for i, (r, p) in enumerate(zip(rows, w), 1):
            wr.writerow([i, r['fn'], r['fn_table'], r['comp'], f"{r['DL']:.4f}", f'{p:.6e}', r['status'],
                         f"{r['nll']:.4f}", f"{r['nll_files']:.4f}"])
    shutil.copy(f'{OLD_IN}/nfw_converged_params.csv', f'{OUT}/nfw_converged_params.csv')
    n99 = int(np.searchsorted(np.cumsum(w), 0.9999) + 1)
    print(f'{len(rows)} functions within {a.max_ddl} nats; 99.99% of Prel: the first {n99} -> {OUT}')


if __name__ == '__main__':
    main()
