"""Extra checks on the cluster top-300 verify run (run_verify_clash.py, verify_top300).

For every function x cluster, the run's own final point (codelen_matches_compN.dat: snapped
params after match.py) is re-evaluated with the validity-checked evaluator (esr_lite.eval_nll)
at N=5000 (the run's grid) and N=20000. Flags:
  repro   : |nll@5000 - ESR final nll| > 0.1, also after nudging the params within the
            8-significant-figure rounding of ESR's output files (the run's number does not reproduce)
  grid    : |nll@20000 - nll@5000| > 0.1 or non-finite   (pole / grid artefact)
  maxiter : the ESR fit hit 999 iterations     (optimiser not converged; info only)
  weak    : count_lowest < 10                  (few starts agreed on the minimum; info only)
A function passes if no cluster has repro or grid.

DL_new = sum_clusters(final nll + codelen) + ayfeyn, as in compare_old_new_esr.py;
DL_new_20000 replaces each cluster's final nll by its N=20000 value.

  python check_top300.py [--run verify_top300 --lib verify_glamdring/lib_top300]
Writes verify_screen_glamdring/check_<run>.csv (per function) and check_<run>_pairs.csv.
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402  (sets single-thread env before numpy/jax)
import numpy as np  # noqa: E402
import reopt_top  # noqa: E402
import esr_lite  # noqa: E402

C = overnight.CLASH
TOL = 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=f'{C}/verify_screen_glamdring')
    ap.add_argument('--run', default='verify_top300')
    ap.add_argument('--lib', default=f'{C}/verify_glamdring/lib_top300')
    a = ap.parse_args()

    names = open(f'{C}/cluster_names.txt').read().splitlines()
    L = overnight.liks()
    sel = list(csv.DictReader(open(f'{a.lib}/selection.csv')))
    pool = {r['fn']: r for r in reopt_top.build_pool(overnight.COMPS, top=None)}
    old = {}
    if os.path.exists(f'{a.dir}/old_vs_new_{a.run}.csv'):
        old = {r['function']: r for r in csv.DictReader(open(f'{a.dir}/old_vs_new_{a.run}.csv'))}

    cache = {}
    rng = np.random.default_rng(0)

    def load(name, comp):
        key = (name, comp)
        if key not in cache:
            d = f'{a.dir}/output_{a.run}_{name}_log'
            mf, ff = f'{d}/codelen_matches_comp{comp}.dat', f'{d}/negloglike_comp{comp}.dat'
            if not (os.path.exists(mf) and os.path.exists(ff)):
                cache[key] = None
            else:
                eqs = open(f'{a.lib}/compl_{comp}/all_equations_{comp}.txt').read().splitlines()
                m = np.atleast_2d(np.loadtxt(mf))
                fits = np.atleast_2d(np.loadtxt(ff))
                # match.py writes one row per all_equations row; a missing MPI chunk shifts every
                # later row onto the wrong function, so refuse a file of the wrong length
                expect = np.loadtxt(f'{a.lib}/compl_{comp}/matches_{comp}.txt').astype(int)
                if len(m) != len(eqs) or np.any(m[:, 2].astype(int) != expect):
                    raise SystemExit(f'{mf}: {len(m)} rows for {len(eqs)} equations or row indices '
                                     f'not aligned with matches_{comp}.txt -- re-run match.py for it')
                res = {}
                for s, row in zip(eqs, m):
                    res.setdefault(s, (row, fits[int(row[2])] if 0 <= int(row[2]) < len(fits) else None))
                cache[key] = res
        return cache[key]

    per_fn, pairs = [], []
    for n_done, r in enumerate(sel):
        comp, fn, lib_s = int(r['comp']), r['function'], r['library_string']
        if load(names[0], comp) is None:
            continue
        r0 = load(names[0], comp)
        if lib_s not in r0 and fn in r0:
            lib_s = fn      # unique string not among all_equations (expanded form): use the table's variant row
        eq, k = esr_lite.get_eq_numpy(lib_s)
        tot = dict(final=0.0, cl=0.0, v20=0.0)
        flags = dict(repro=0, grid=0, maxiter=0, weak=0)
        ok = True
        for ci, name in enumerate(names):
            res = load(name, comp)
            if res is None or lib_s not in res:
                ok = False
                break
            row, fit = res[lib_s]
            final, cl = float(row[0]), float(row[1])
            p = [float(v) for v in row[3:3 + k]]
            v5 = esr_lite.eval_nll(eq, *L[ci], p, 5000)
            if not (math.isfinite(v5) and math.isfinite(final) and abs(v5 - final) <= TOL):
                # ESR writes params with 8 significant figures; a fit pressed against one of
                # the integrator's own cuts (density < -1e-8, pole guard) can be pushed just
                # across it by that rounding. Retry within the rounding before calling it
                # non-reproducible.
                p0 = np.array(p)
                for _ in range(40):
                    q = list(p0 * (1 + rng.uniform(-1, 1, k) * 5e-8))
                    w = esr_lite.eval_nll(eq, *L[ci], q, 5000)
                    if math.isfinite(w) and math.isfinite(final) and abs(w - final) <= TOL:
                        p, v5 = q, w
                        break
            v20 = esr_lite.eval_nll(eq, *L[ci], p, 20000)
            f = dict(
                repro=not (math.isfinite(v5) and math.isfinite(final) and abs(v5 - final) <= TOL),
                grid=not (math.isfinite(v5) and math.isfinite(v20) and abs(v20 - v5) <= TOL),
                maxiter=fit is not None and fit[6] >= 999,
                weak=fit is not None and fit[5] < 10)
            for key in flags:
                flags[key] += int(f[key])
            tot['final'] += final
            tot['cl'] += cl
            tot['v20'] += v20
            pairs.append(dict(rank=r['rank'], comp=comp, cluster=name, function=fn,
                              esr_final=final, nll_5000=v5, nll_20000=v20, codelen=cl,
                              **{kk: int(vv) for kk, vv in f.items()}))
        if not ok:
            continue
        if fn in pool:
            ay = float(pool[fn]['ayfeyn'])
        else:   # not an ESR-table function (e.g. the standard profiles, lib_profiles): the library's aifeyn
            _eqs = open(f'{a.lib}/compl_{comp}/all_equations_{comp}.txt').read().splitlines()
            _ay = open(f'{a.lib}/compl_{comp}/aifeyn_{comp}.txt').read().split()
            ay = float(_ay[_eqs.index(lib_s)]) if lib_s in _eqs else math.nan
        o = old.get(fn, {})
        per_fn.append(dict(
            rank_old=int(r['rank']), comp=comp, function=fn,
            DL_old=float(o['DL_old']) if o else float(r['DL_CLASH']),
            DL_new=tot['final'] + tot['cl'] + ay,
            DL_new_20000=tot['v20'] + tot['cl'] + ay,
            n_clusters_failing=sum(1 for pp in pairs[-len(names):]
                                   if pp['repro'] or pp['grid']),
            **{f'n_{kk}': vv for kk, vv in flags.items()}))
        if n_done % 20 == 0:
            print(f'{n_done}/{len(sel)}', flush=True)

    for o in per_fn:
        o['passes'] = int(o['n_clusters_failing'] == 0 and math.isfinite(o['DL_new']))
    per_fn.sort(key=lambda o: (not o['passes'], o['DL_new'] if math.isfinite(o['DL_new']) else 1e99))
    for i, o in enumerate(per_fn):
        o['rank_new'] = i if o['passes'] else ''

    out = f'{a.dir}/check_{a.run}.csv'
    with open(out, 'w', newline='') as fh:
        cols = ['rank_new', 'rank_old', 'comp', 'function', 'DL_old', 'DL_new', 'DL_new_20000', 'passes',
                'n_clusters_failing', 'n_repro', 'n_grid', 'n_maxiter', 'n_weak']
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(per_fn)
    with open(f'{a.dir}/check_{a.run}_pairs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)

    npass = sum(o['passes'] for o in per_fn)
    print(f'{len(per_fn)} functions checked, {npass} pass, {len(per_fn) - npass} fail')
    for key in ('repro', 'grid', 'maxiter', 'weak'):
        print(f'  functions with >=1 cluster flagged {key}: {sum(o[f"n_{key}"] > 0 for o in per_fn)}')
    print('top 15 passing, by DL_new:')
    for o in [o for o in per_fn if o['passes']][:15]:
        print(f"  {o['rank_new']:3d}  old #{o['rank_old']:3d}  c{o['comp']}  DL {o['DL_old']:8.2f} -> "
              f"{o['DL_new']:8.2f} (@20000 {o['DL_new_20000']:8.2f})  {o['function']}")
    print(f'-> {out}')


if __name__ == '__main__':
    main()
