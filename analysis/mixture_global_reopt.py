"""Universal-vs-mixture profile analysis (mixture_global.py, paper section 5.4 / Table 4) on the
RE-OPTIMISED results (overnight.py tables), runnable locally.

Reuses mixture_global.py's solvers unchanged (universal_model, best_pair_model,
best_greedy_pair_model, per_cluster_model, assignment_cost). Only the input changes:
  L[i, j] = -logL_i + codelen_i of function j on cluster i, from the converged,
            quadrature-confirmed fits (per-cluster values from codelen_lite.best_description)
  lib[j]  = ayfeyn of function j (its one-off function cost)
instead of codelen_matches_comp*.dat on the cluster.

Runs (each written to tables/universal/<run>/):
  esr_top20         : top-20 ESR functions by DL (the paper's pool)
  esr_top20_profiles: + the 8 standard profiles as candidates
  esr_all           : per-cluster/pair models over ALL re-optimised OK functions (replaces
                      the full-library model, which needs the per-cluster cluster files)
Sanity check printed: the universal M=1 total must equal the best single-function DL.

Inputs: results_sqrt_grid/reoptimised/universal/inputs/universal_inputs.json (default when it
exists): per function / standard profile its status, DL, ayfeyn and per-cluster -logL and
codelen, exported from the re-optimisation working files with --export-inputs. With
--inputs overnight the working files (~/clash_overnight, overnight.all_final) are read directly.

Usage:  python mixture_global_reopt.py [--assignment entropy|enumerative] [--restarts 20]
        python mixture_global_reopt.py --export-inputs      # (re)write the json from the working files
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import mixture_global as mg  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
UNIV = os.path.join(HERE, 'results_sqrt_grid', 'reoptimised', 'universal')
INPUTS_JSON = os.path.join(UNIV, 'inputs', 'universal_inputs.json')
KEEP = ('fn', 'comp', 'profile', 'is_profile', 'status', 'DL_rank', 'ayfeyn', 'nll_final_clusters',
        'codelen_clusters')


def export_inputs(path=INPUTS_JSON):
    """Every final ESR record and standard-profile record, only the fields this analysis uses."""
    import json
    rec = {'functions': [{k: r.get(k) for k in KEEP} for r in overnight.all_final().values()],
           'profiles': [{k: r.get(k) for k in KEEP} for r in overnight.all_final(profiles=True).values()]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(rec, f, default=float)
    print(f"exported {len(rec['functions'])} functions + {len(rec['profiles'])} profiles -> {path}")


RECORDS = None   # {'functions': [...], 'profiles': [...]}, set in main()


def pool(kind, top_n):
    funcs = [r for r in RECORDS['functions'] if r['status'] == 'OK']
    funcs.sort(key=lambda r: r['DL_rank'])
    out = funcs[:top_n] if kind.startswith('esr_top') else funcs
    if kind.endswith('profiles'):
        out = out + sorted([p for p in RECORDS['profiles'] if p['status'] == 'OK'],
                           key=lambda r: r['DL_rank'])
    # Only functions with a finite fit on EVERY cluster: mixture_global.optimal_pair drops
    # clusters that are inf on both sides of a pair, so a pair of such functions would be
    # scored on fewer clusters and look spuriously good (seen: 134.06 over 14/20 clusters,
    # from comp-10 forms with a1=-inf -> nan codelen in some clusters).
    def all_finite(r):
        return all(n == n and c == c and abs(n) != float('inf') and abs(c) != float('inf')
                   for n, c in zip(r['nll_final_clusters'], r['codelen_clusters']))
    return [r for r in out if all_finite(r)]


def matrices(recs, n_clusters):
    F = len(recs)
    NEG = np.full((n_clusters, F), np.inf)
    COD = np.full((n_clusters, F), np.inf)
    for j, r in enumerate(recs):
        for i in range(n_clusters):
            n, c = r['nll_final_clusters'][i], r['codelen_clusters'][i]
            if n == n and c == c:
                NEG[i, j], COD[i, j] = n, c
    # profiles: the ESR library's aifeyn (profile_aifeyn.py), not the stored string-parse value
    pa = {}
    pa_path = os.path.join(HERE, 'results_sqrt_grid', 'reoptimised', 'profile_aifeyn.csv')
    if os.path.exists(pa_path):
        import csv
        pa = {r['profile']: float(r['aifeyn_esr']) for r in csv.DictReader(open(pa_path))}
    lib = np.array([pa.get(r.get('profile'), r['ayfeyn']) if r.get('is_profile') else r['ayfeyn'] for r in recs])
    return NEG + COD, NEG, COD, lib


def label(r):
    return f"{r['profile']} [profile]" if r.get('is_profile') else r['fn']


def run(name, recs, clusters, assignment, restarts, out_root):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    L, NEG, COD, lib = matrices(recs, len(clusters))
    names = [label(r) for r in recs]
    lines = [f'=== {name}: {len(recs)} candidate functions x {len(clusters)} clusters, assignment={assignment} ===']

    m1 = mg.universal_model(L, lib, assignment)
    m2, pair_rows = mg.best_pair_model(L, lib, assignment, NEG, COD)
    m2g, gpair_rows = mg.best_greedy_pair_model(L, lib, assignment, NEG, COD)
    mN = mg.per_cluster_model(L, lib, assignment, restarts)

    best_dl = min(r['DL_rank'] for r in recs)
    lines.append(f'sanity: universal M=1 total {m1["total"]:.2f}  vs  best single-function DL {best_dl:.2f}'
                 f'  ({"OK" if abs(m1["total"] - best_dl) < 1e-6 else "DIFFERENT - check"})')

    rows = [('Universal (M=1)', 1, m1)]
    if m2 is not None:
        rows.append(('Two profiles (global)', 2, m2))
    if m2g is not None:
        rows.append(('Two profiles (greedy)', 2, m2g))
    rows.append((f'Per-cluster ({len(recs)} pool)', mN['M'], mN))
    hdr = (f"{'Model':<26}{'M':>4}{'Fit (resid+param)':>20}{'Function cost':>16}{'Assignment':>14}"
           f"{'Total L(D)':>14}")
    tab = [hdr, '-' * len(hdr)]
    for nm, M, m in rows:
        tab.append(f"{nm:<26}{M:>4}{m['fit']:>20.2f}{m['lib']:>16.2f}{m['assign_cost']:>14.2f}{m['total']:>14.2f}")
    (out / 'model_comparison.txt').write_text('\n'.join(tab) + '\n')
    lines += tab
    lines.append(f"\nUniversal (M=1): {names[m1['func']]}")
    if m2 is not None:
        lines.append(f"Two profiles (global): A = {names[m2['func_a']]} (n={m2['n_a']}),  "
                     f"B = {names[m2['func_b']]} (n={m2['n_b']});  global {m2['total']:.2f} vs greedy "
                     f"{m2['total_greedy']:.2f}")
        on_b = [clusters[i] for i in np.where((~m2['to_a']) & m2['keep'])[0]]
        on_a = [clusters[i] for i in np.where(m2['to_a'] & m2['keep'])[0]]
        lines.append(f"    on A: {', '.join(on_a)}")
        lines.append(f"    on B: {', '.join(on_b)}")
    lines.append(f"Per-cluster: M={mN['M']} functions, total {mN['total']:.2f} (greedy per-cluster "
                 f"{mN['greedy_total']:.2f} with M={mN['greedy_M']})")
    for u in np.where(mN['counts'] > 0)[0]:
        lines.append(f"    n={mN['counts'][u]:>3}  {names[u]}")

    def write_pairs(path, prs):
        with open(path, 'w') as f:
            h = (f"{'func_A':<44}{'func_B':<44}{'NegL':>10}{'CodeL':>10}{'Lib':>9}{'Assign':>9}"
                 f"{'Total_DL':>11}{'n_A':>5}{'n_B':>5}")
            f.write(h + '\n' + '-' * len(h) + '\n')
            for r in prs:
                f.write(f"{names[r['a']][:42]:<44}{names[r['b']][:42]:<44}{r['neg']:>10.2f}{r['cod']:>10.2f}"
                        f"{r['lib']:>9.2f}{r['assign']:>9.2f}{r['total']:>11.2f}{r['n_a']:>5}{r['n_b']:>5}\n")
    if pair_rows:
        write_pairs(out / 'two_func_pairs_global.txt', pair_rows)
    if gpair_rows:
        write_pairs(out / 'two_func_pairs_greedy.txt', gpair_rows)
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assignment', choices=['entropy', 'enumerative'], default='entropy')
    ap.add_argument('--restarts', type=int, default=20)
    ap.add_argument('--top-n', type=int, default=20)
    ap.add_argument('--inputs', default=None,
                    help=f'json from --export-inputs (default {INPUTS_JSON} if it exists), or "overnight"')
    ap.add_argument('--export-inputs', action='store_true', help='write the json from the working files and exit')
    ap.add_argument('--out', default=UNIV, help='output directory (default results_sqrt_grid/reoptimised/universal)')
    a = ap.parse_args()
    global RECORDS
    if a.export_inputs:
        export_inputs()
        return
    src = a.inputs or (INPUTS_JSON if os.path.exists(INPUTS_JSON) else 'overnight')
    if src == 'overnight':
        RECORDS = {'functions': list(overnight.all_final().values()),
                   'profiles': list(overnight.all_final(profiles=True).values())}
    else:
        import json
        RECORDS = json.load(open(src))
    print(f'inputs: {src}')
    clusters = open(os.path.join(HERE, 'cluster_names.txt')).read().split()
    out_root = Path(a.out)
    for name in ('esr_top20', 'esr_top20_profiles', 'esr_all'):
        run(name, pool(name, a.top_n), clusters, a.assignment, a.restarts, out_root)
    print(f'-> {out_root}')


if __name__ == '__main__':
    main()
