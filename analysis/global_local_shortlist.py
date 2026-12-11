"""Shortlist (function, global-parameter subset) candidates for global/local fits, from the
re-optimised converged per-cluster fits. Replaces get_global_local.py's estimate, which used
the stored (unreliable) Deltas and only the codelen side.

Convention (fit_mixed_params_clash.py): global params are shared by all clusters and encoded ONCE,
with Delta = sqrt(12)/sqrt(sum_clusters Fisher); local params are encoded per cluster.
DL = total -logL + codelen + aifeyn.

For each function (best UNPINNED fit per cluster) and each non-empty subset S of its params:
  saving = sum_c codelen_c(S) - codelen_global(S)
           codelen_c(j) = log2 + log(|th_cj| / min(Delta_cj, |th_cj|)), Delta from the Fisher
           diagonal at that cluster (codelen_lite convention); codelen_global(j) the same with
           the summed Fisher at the pooled value.
  dnll   = 1/2 sum_c (th_cS - th_S)^T P_cS (th_cS - th_S),  P_cS = inv((H_c^-1)_SS): the
           PROFILE precision of S (locals re-adjust), th_S its precision-weighted mean.
  est_DL = DL_now - saving + dnll        (quadratic approximation; flagged when the fits are
           far outside its validity, e.g. th ~ 1e-68 inside |a|^x)
Params inside Abs() are pooled by magnitude. Output: tables/global_local_shortlist.csv/.txt.
Usage: python global_local_shortlist.py [--top 60] [--workers 6]
"""
import argparse
import csv
import glob
import itertools
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import reopt_top  # noqa: E402


def abs_only(fn, j):
    """True if a{j} only ever appears as Abs(a{j}) (its sign is irrelevant)."""
    total = len(re.findall(rf'\ba{j}\b', fn))
    return total > 0 and total == len(re.findall(rf'Abs\(a{j}\)', fn))


def analyse(args):
    rec, params, L = args
    import numpy as np
    import codelen_lite
    fn = rec['fn']
    eq, k = reopt_top.get_eq(fn)
    th, F, Hinv, ok = [], [], [], []
    for c, lik in enumerate(L):
        p = [float(v) for v in params[c][:k]]
        m = codelen_lite.ClusterModel(eq, k, lik, reopt_top.N_FINE)
        try:
            H = np.array(m._h(np.array(p)))
            Hi = np.linalg.inv(H)
            good = np.all(np.isfinite(H)) and np.all(np.isfinite(Hi)) and np.all(np.diag(H) > 0) \
                and np.all(np.diag(Hi) > 0)
        except Exception:
            H, Hi, good = np.full((k, k), np.nan), np.full((k, k), np.nan), False
        th.append(p)
        F.append(np.diag(H) if good else np.full(k, np.nan))
        Hinv.append(Hi)
        ok.append(good)
    th = np.array(th)
    for j in range(k):
        if abs_only(fn, j):
            th[:, j] = np.abs(th[:, j])
    F = np.array(F)
    out = []
    if not all(ok):
        return [{'fn': fn, 'comp': rec['comp'], 'S': '', 'note': f'Hessian unusable in {ok.count(False)} clusters'}]

    def cl_term(p, delta):
        if p == 0 or not math.isfinite(delta) or delta <= 0:
            return 0.0
        return math.log(2.0) + math.log(abs(p) / min(delta, abs(p)))

    for r in range(1, k + 1):
        for S in itertools.combinations(range(k), r):
            S = list(S)
            P = [np.linalg.inv(Hi[np.ix_(S, S)]) for Hi in Hinv]
            Psum = sum(P)
            try:
                tbar = np.linalg.solve(Psum, sum(Pc @ th[c, S] for c, Pc in enumerate(P)))
            except np.linalg.LinAlgError:
                continue
            dnll = 0.5 * sum(float((th[c, S] - tbar) @ P[c] @ (th[c, S] - tbar)) for c in range(len(P)))
            local = sum(cl_term(th[c, j], math.sqrt(12.0 / F[c, j])) for c in range(len(P)) for j in S)
            Fg = F[:, S].sum(axis=0)
            glob_cl = sum(cl_term(tbar[i], math.sqrt(12.0 / Fg[i])) for i in range(len(S)))
            saving = local - glob_cl
            spread = float(np.max(np.ptp(np.log10(np.abs(th[:, S]) + 1e-300), axis=0)))
            out.append({'fn': fn, 'comp': rec['comp'], 'S': ','.join(f'a{j}' for j in S), 'DL_now': rec['DL_rank'],
                        'saving': saving, 'dnll': dnll, 'est_DL': rec['DL_rank'] - saving + dnll,
                        'pooled': ' '.join(f'{v:.4g}' for v in tbar),
                        'note': 'param spans >6 decades across clusters: quadratic approx unreliable'
                        if spread > 6 else ''})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=60)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    import numpy as np
    finals = overnight.all_final()
    ranked = [r for r in sorted(finals.values(), key=lambda r: r['DL_rank']) if r['status'] == 'OK']
    seen, pool = set(), []
    for r in ranked:                       # distinct fits only (rewrites share a fit)
        key = tuple(np.round(r['nll_final_clusters'], 2))
        if key in seen:
            continue
        seen.add(key)
        pool.append(r)
        if len(pool) == a.top:
            break
    best = {}                              # best UNPINNED per-cluster params
    for p in glob.glob(f'{overnight.OUT}/*_converged.jsonl'):
        for s in overnight.read_jsonl(p):
            if s.get('is_profile'):
                continue
            t = sum(s['nll_fine_clusters'])
            if t == t and (s['fn'] not in best or t < best[s['fn']][0]):
                best[s['fn']] = (t, s['params'])
    L = overnight.liks()
    jobs = [(r, best.get(r['fn'], (0, r['params']))[1], L) for r in pool]
    overnight.WORKERS = a.workers
    rows = []
    for res in overnight.pool_map(analyse, jobs):
        rows += res
    rows = [r for r in rows if r.get('S')]
    rows.sort(key=lambda r: r['est_DL'])
    best_dl = ranked[0]['DL_rank']
    cols = ['fn', 'comp', 'S', 'DL_now', 'saving', 'dnll', 'est_DL', 'pooled', 'note']
    for d in (overnight.TABLES, overnight.MIRROR):
        with open(f'{d}/global_local_shortlist.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow({k: (f'{v:.2f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'best current DL {best_dl:.2f}; {len(rows)} (function, subset) candidates from {len(pool)} distinct fits')
    print(f"{'est_DL':>8} {'DL_now':>8} {'saving':>8} {'dnll':>8}  {'global':<10} function")
    for r in rows[:30]:
        print(f"{r['est_DL']:8.2f} {r['DL_now']:8.2f} {r['saving']:8.2f} {r['dnll']:8.2f}  {r['S']:<10} "
              f"{r['fn']}  {('[' + r['note'] + ']') if r['note'] else ''}")


if __name__ == '__main__':
    main()
