"""Ranks 300-999 of the ORIGINAL cluster ranking (results_original_glamdring/ranking_all_comps_dedup.csv):
which are worth re-running with ESR at N=5000?

Step 1  remove functions already re-run by ESR (complete runs only), matched by same-DL group
        (original DL to 2 d.p., same rule as the ranking's de-duplication):
          verify_top300 (all comps), verify_window_optimiser, verify_screen comps 5 and 7.
Step 2  grid check: ESR's original per-cluster params (output_WL_<cluster>/codelen_matches_compN.dat,
        the row of the variant listed in final_N.dat) re-evaluated with esr_lite.eval_nll at
        N=1000 (must reproduce ESR's -logL), 5000 and 20000.
          DL_5000 = sum_clusters nll@5000 + original codelen + aifeyn
        A function whose DL_5000 is far above its original DL only ranked there because of the
        N=1000 grid; one that is stable keeps (at most) its original DL.

  python screen_window_original.py [--lo 300 --hi 1000 --workers 3]
Work files in ~/clash_overnight/window_original/; results copied to
results_original_glamdring/window_300_1000_{remaining,grid}.csv
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402  (single-thread env before numpy/jax)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C = overnight.CLASH
R = f'{C}/results_original_glamdring'
OUT = f'{C}/verify_screen_glamdring/output'
LIB = f'{C}/../esr/function_library/core_maths'
WORK = os.path.expanduser('~/clash_overnight/window_original')
DONE_RUNS = [('verify_glamdring/lib_top300', None),
             ('verify_glamdring/lib_window_optimiser', None),
             ('verify_glamdring/lib_screen_200_1000', {5, 7})]


def lib_index(comp):
    alleq = open(f'{LIB}/compl_{comp}/all_equations_{comp}.txt').read().splitlines()
    m = np.loadtxt(f'{LIB}/compl_{comp}/matches_{comp}.txt').astype(int)
    row, uidx = {}, {}
    for r, (s, i) in enumerate(zip(alleq, m)):
        row.setdefault(s, r)
        uidx.setdefault(s, i)
    return row, uidx


def step1(lo, hi):
    rank = pd.read_csv(f'{R}/ranking_all_comps_dedup.csv')
    dl_of = {}       # (comp, unique idx) -> original DL
    idx = {}
    for c in range(5, 11):
        idx[c] = lib_index(c)
        f = pd.read_csv(f'{R}/final_{c}.dat', sep=';', header=None, usecols=[1, 2])
        for s, d in zip(f[1], f[2]):
            dl_of[(c, idx[c][1].get(s))] = d
    done = {}
    for lib, comps in DONE_RUNS:
        for r in csv.DictReader(open(f'{C}/{lib}/selection.csv')):
            c = int(r['comp'])
            if comps is not None and c not in comps:
                continue
            for s in (r['library_string'], r['function']):
                d = dl_of.get((c, idx[c][1].get(s)))
                if d is not None and np.isfinite(d):
                    done.setdefault(round(d, 2), lib.split('/')[-1])
    win = rank[(rank['rank'] >= lo) & (rank['rank'] < hi)].copy()
    win['already_run_in'] = [done.get(round(d, 2), '') for d in win.DL]
    win['row'] = [idx[int(c)][0][s] for c, s in zip(win.comp, win.function)]
    return win, idx


def extract_params(rem):
    """one pass over each cluster file: rows of the listed variants -> nll, codelen, params"""
    names = open(f'{C}/cluster_names.txt').read().splitlines()
    out = {}
    for c in sorted(rem.comp.unique()):
        need = {int(r): fn for r, fn in zip(rem[rem.comp == c].row, rem[rem.comp == c].function)}
        for ci, name in enumerate(names):
            got = {}
            start = 0
            for ch in pd.read_csv(f'{OUT}/output_WL_{name}/codelen_matches_comp{c}.dat', sep=r'\s+',
                                  header=None, usecols=list(range(7)), dtype=np.float64, chunksize=500_000):
                a = ch.to_numpy()
                for r in need:
                    if start <= r < start + len(a):
                        got[r] = a[r - start]
                start += len(a)
            for r, fn in need.items():
                v = got[r]
                out.setdefault(fn, dict(comp=int(c), nll=[None] * len(names), cl=[None] * len(names),
                                        p=[None] * len(names)))
                out[fn]['nll'][ci] = float(v[0]); out[fn]['cl'][ci] = float(v[1])
                out[fn]['p'][ci] = [float(x) for x in v[3:7]]
            print(f'  comp {c}: {name} done', flush=True)
    return out


_L = None


def _init():
    global _L
    _L = overnight.liks()


def eval_fn(args):
    fn, d = args
    import esr_lite
    eq, k = esr_lite.get_eq_numpy(fn)
    res = {}
    for N in (1000, 5000, 20000):
        res[N] = [esr_lite.eval_nll(eq, *_L[ci], d['p'][ci][:k], N) for ci in range(len(_L))]
    return fn, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lo', type=int, default=300)
    ap.add_argument('--hi', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)

    win, _ = step1(a.lo, a.hi)
    win.to_csv(f'{WORK}/window_{a.lo}_{a.hi}_remaining.csv', index=False)
    rem = win[win.already_run_in == '']
    print(f'step 1: ranks {a.lo}-{a.hi - 1}: {len(win)} functions, already re-run: {len(win) - len(rem)} '
          f'({win.already_run_in[win.already_run_in != ""].value_counts().to_dict()}), remaining {len(rem)}; '
          f'by comp {rem.comp.value_counts().sort_index().to_dict()}', flush=True)

    pf = f'{WORK}/params_{a.lo}_{a.hi}.json'
    if os.path.exists(pf):
        params = json.load(open(pf))
    else:
        params = extract_params(rem)
        json.dump(params, open(pf, 'w'))

    ef = f'{WORK}/grid_{a.lo}_{a.hi}.jsonl'
    have = set()
    if os.path.exists(ef):
        have = {json.loads(l)['function'] for l in open(ef)}
    todo = [(fn, params[fn]) for fn in rem.function if fn not in have]
    print(f'step 2: {len(todo)} functions to evaluate ({len(have)} done)', flush=True)
    if todo:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.workers, initializer=_init) as pool, open(ef, 'a') as f:
            for i, (fn, res) in enumerate(pool.imap_unordered(eval_fn, todo)):
                f.write(json.dumps(dict(function=fn, res=res)) + '\n'); f.flush()
                if i % 25 == 0:
                    print(f'  {i + 1}/{len(todo)}', flush=True)

    ev = {}
    for l in open(ef):
        o = json.loads(l); ev[o['function']] = {int(k): v for k, v in o['res'].items()}
    rows = []
    for r in rem.itertuples():
        d, e = params[r.function], ev[r.function]
        s = {N: sum(e[N]) for N in e}
        nll_esr = sum(d['nll']); cl = sum(d['cl']); ay = r.aifeyn
        repro = max(abs(x - y) for x, y in zip(e[1000], d['nll']) if math.isfinite(x) and math.isfinite(y)) \
            if all(map(math.isfinite, e[1000])) else math.inf
        g = [abs(x - y) if math.isfinite(x) and math.isfinite(y) else math.inf for x, y in zip(e[20000], e[5000])]
        rows.append(dict(rank=r.rank, comp=r.comp, function=r.function, DL_original=r.DL,
                         nll_esr_1000=nll_esr, nll_1000=s[1000], nll_5000=s[5000], nll_20000=s[20000],
                         repro_max_cluster=repro, DL_5000=s[5000] + cl + ay, DL_20000=s[20000] + cl + ay,
                         dDL_5000=s[5000] + cl + ay - r.DL,
                         n_clusters_grid_fail=sum(x > 0.1 for x in g)))
    out = pd.DataFrame(rows)
    out.to_csv(f'{WORK}/window_{a.lo}_{a.hi}_grid.csv', index=False)
    for fn in (f'window_{a.lo}_{a.hi}_remaining.csv', f'window_{a.lo}_{a.hi}_grid.csv'):
        shutil.copy(f'{WORK}/{fn}', f'{R}/{fn}')
    print(f'-> {R}/window_{a.lo}_{a.hi}_grid.csv')


if __name__ == '__main__':
    main()
