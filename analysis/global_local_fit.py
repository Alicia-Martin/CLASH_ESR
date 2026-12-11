"""Joint global/local fits (fit_mixed_params_clash.py convention), on the jitted CLASH likelihood.

A function with parameter subset S declared GLOBAL: S is shared by all 20 clusters, the
other ("local") params are fitted per cluster, all jointly.
  DL = sum_c -logL_c + codelen_local + codelen_global + ayfeyn
  codelen_local : per cluster, local params only (codelen_lite convention: Delta =
                  sqrt(12)/sqrt(F_jj) at that cluster, integral fallback, capped at |p|),
                  ESR snapping: only locals with Delta >= |p| may be set to 0 (every subset
                  of those, no refit, Delta kept at the fit; keep if -logL + codelen improves)
  codelen_global: global params encoded ONCE, Fisher summed over clusters
                  (Delta = sqrt(12)/sqrt(sum_c F_c,jj)), same ESR snapping on the total DL
Optimisation (per candidate): joint BFGS over all params (jitted value+grad of the summed
-logL) from many starts -- the precision-weighted pooled value, each cluster's own value,
the median, and random global values -- with locals warm-started from the per-cluster
best fits; best few refined at N=5000; then alternating polish (locals per cluster given
globals, globals given locals). Accepted only if valid at N=20000 in every cluster; final
adaptive-quadrature check is a separate pass (global_local_quad, Python with quadax).

Usage:
  python global_local_fit.py run --cands FILE.csv [--random 40] [--workers 6]
      FILE.csv columns: fn,S   (S like "a2" or "a0,a2")
Output: ~/clash_overnight/GL_results.jsonl (resumable) and tables/global_local_results.csv
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402  (single-thread env before numpy/jax)
import reopt_top  # noqa: E402

N_COARSE, N_FINE, N_VERIFY = reopt_top.N_COARSE, reopt_top.N_FINE, reopt_top.N_VERIFY
N_REFINE, POLISH_ROUNDS = 5, 3


def best_unpinned():
    best = {}
    for p in glob.glob(f'{overnight.OUT}/*_converged.jsonl'):
        for s in overnight.read_jsonl(p):
            if s.get('is_profile'):
                continue
            t = sum(s['nll_fine_clusters'])
            if t == t and (s['fn'] not in best or t < best[s['fn']][0]):
                best[s['fn']] = (t, s['params'])
    return {fn: v[1] for fn, v in best.items()}


def work(args):
    rec, S, th0, L, n_random, seed = args
    import numpy as np
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    import esr_lite
    import codelen_lite

    fn = rec['fn']
    eq, k = reopt_top.get_eq(fn)
    S = sorted(S)
    loc = [j for j in range(k) if j not in S]
    nC, nS, nL = len(L), len(S), len(loc)
    rng = np.random.default_rng(seed)
    th0 = np.array([list(p[:k]) + [0.0] * (k - len(p[:k])) for p in th0], dtype=float)

    def assemble(x):          # packed vector -> (nC, k) params
        g = x[:nS]
        rows = []
        for c in range(nC):
            p = jnp.zeros(k)
            p = p.at[jnp.array(S)].set(g) if nS else p
            if nL:
                p = p.at[jnp.array(loc)].set(x[nS + c * nL: nS + (c + 1) * nL])
            rows.append(p)
        return rows

    def make_total(N):
        def total(x):
            ps = assemble(x)
            return sum(esr_lite.nll_jax(eq, *L[c], ps[c], N) for c in range(nC))
        return jax.jit(jax.value_and_grad(total))

    vg = {N_COARSE: make_total(N_COARSE), N_FINE: make_total(N_FINE)}

    def fg(x, N):
        try:
            v, g = vg[N](jnp.array(x))
            v = float(v)
            g = np.nan_to_num(np.array(g), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            return 1e12, np.zeros(len(x))
        return (v, g) if np.isfinite(v) else (1e12, np.zeros(len(x)))

    def bfgs(x0, N, maxiter=2000):
        try:
            r = minimize(fg, np.array(x0, float), args=(N,), jac=True, method='BFGS',
                         options={'maxiter': maxiter, 'gtol': 1e-6})
            return np.array(r.x)
        except Exception:
            return np.array(x0, float)

    def pack(g, locs):
        return np.concatenate([np.array(g, float)] + [np.array(l, float) for l in locs])

    def per_cluster_valid(x, N):
        ps = [np.array(p) for p in assemble(jnp.array(x))]
        vals = [esr_lite.eval_nll(eq, *L[c], list(ps[c]), N) for c in range(nC)]
        return vals

    locs0 = [th0[c, loc] for c in range(nC)]
    gS = th0[:, S] if nS else np.zeros((nC, 0))
    starts = [np.median(gS, axis=0), np.median(np.abs(gS), axis=0)]
    starts += [gS[c] for c in range(nC)]
    for _ in range(n_random):
        starts.append(10 ** rng.uniform(-4, 4, nS) * rng.choice([-1, 1], nS))
    stage = []
    for g in starts:
        x = bfgs(pack(g, locs0), N_COARSE)
        stage.append((fg(x, N_COARSE)[0], x))
    stage.sort(key=lambda t: t[0])

    best_v, best_x = math.inf, None
    for v, x in stage[:N_REFINE]:
        if v >= 1e12:
            continue
        x = bfgs(x, N_FINE)
        # alternating polish: each cluster's locals given globals, then globals given locals
        for _ in range(POLISH_ROUNDS):
            for c in range(nC):
                if not nL:
                    break
                sl = slice(nS + c * nL, nS + (c + 1) * nL)

                def f_loc(lc, c=c, sl=sl, x=x):
                    xx = np.array(x)
                    xx[sl] = lc
                    return fg(xx, N_FINE)
                try:
                    r = minimize(lambda lc: f_loc(lc)[0], x[sl], method='Nelder-Mead',
                                 options={'maxiter': 400, 'xatol': 1e-10, 'fatol': 1e-9})
                    xx = np.array(x)
                    xx[sl] = r.x
                    if fg(xx, N_FINE)[0] < fg(x, N_FINE)[0]:
                        x = xx
                except Exception:
                    pass
            x = bfgs(x, N_FINE, 500)
        vals20 = per_cluster_valid(x, N_VERIFY)
        if not all(np.isfinite(vals20)):
            continue
        v5 = fg(x, N_FINE)[0]
        if v5 < best_v:
            best_v, best_x = v5, x
    if best_x is None:
        return {'fn': fn, 'S': S, 'comp': rec['comp'], 'status': 'NO-VALID-FIT'}

    P = np.array([np.array(p) for p in assemble(jnp.array(best_x))])
    nll_c = per_cluster_valid(best_x, N_FINE)
    models = [codelen_lite.ClusterModel(eq, k, L[c], N_FINE) for c in range(nC)]

    # ---- local codelen per cluster (ESR snapping over the LOCAL params) ----
    # Delta at the fit; only locals with Delta >= |p| (< 1 step) may be set to 0, every subset
    # of those, no refit, the others keep their Delta at the fit.
    local_total, nll_tot = 0.0, 0.0
    for c in range(nC):
        p = P[c].copy()
        if not nL:
            nll_tot += nll_c[c]
            continue
        _, det = models[c].codelen(p, return_details=True)

        def local_cl(q, det=det, p=p):
            return sum(math.log(2.0) + math.log(abs(p[j]) / det[j]['delta']) for j in loc
                       if q[j] != 0 and j in det)

        best = (nll_c[c] + local_cl(p), nll_c[c], p)
        unresolved = [j for j in loc if p[j] != 0 and j in det and not det[j]['delta'] < abs(p[j])]
        for r in range(1, len(unresolved) + 1):
            for Z in itertools.combinations(unresolved, r):
                q = p.copy()
                q[list(Z)] = 0.0
                if not np.isfinite(esr_lite.eval_nll(eq, *L[c], list(q), N_VERIFY)):
                    continue
                n = esr_lite.eval_nll(eq, *L[c], list(q), N_FINE)
                t = n + local_cl(q)
                if t < best[0] - 1e-8:
                    best = (t, n, q)
        P[c] = best[2]
        nll_tot += best[1]
        local_total += best[0] - best[1]

    # ---- global codelen: encoded once, Fisher summed over clusters (at the fit) ----
    Fsum = np.zeros(k)
    for c in range(nC):
        Fsum += np.nan_to_num(models[c].fisher_diag(P[c]), nan=0.0, posinf=0.0)
    dglob = {j: (min(math.sqrt(12.0 / Fsum[j]), abs(P[0, j])) if Fsum[j] > 0 else abs(P[0, j]))
             for j in S if P[0, j] != 0}

    def global_cl(Pm):
        return sum(math.log(2.0) + math.log(abs(P[0, j]) / dglob[j]) for j in dglob if Pm[0, j] != 0)

    best_tot = (nll_tot + local_total + global_cl(P), P.copy(), nll_tot)
    unresolved_g = [j for j, d in dglob.items() if not d < abs(P[0, j])]
    for r in range(1, len(unresolved_g) + 1):   # ESR snapping of the global params (total DL)
        for Z in itertools.combinations(unresolved_g, r):
            Q = P.copy()
            Q[:, list(Z)] = 0.0
            vals = [esr_lite.eval_nll(eq, *L[c], list(Q[c]), N_VERIFY) for c in range(nC)]
            if not all(np.isfinite(vals)):
                continue
            n = sum(esr_lite.eval_nll(eq, *L[c], list(Q[c]), N_FINE) for c in range(nC))
            t = n + local_total + global_cl(Q)
            if t < best_tot[0] - 1e-8:
                best_tot = (t, Q, n)
    total, P, nll_tot = best_tot
    DL = total + rec['ayfeyn']
    return {'fn': fn, 'S': S, 'comp': rec['comp'], 'status': 'OK', 'nll': float(nll_tot),
            'codelen_local': float(local_total), 'codelen_global': float(total - nll_tot - local_total),
            'ayfeyn': rec['ayfeyn'], 'DL': float(DL), 'DL_esr': rec['DL_rank'],
            'global_values': [float(P[0, j]) for j in S],
            'params': [[float(v) for v in P[c]] for c in range(nC)]}


def run(cands_path, n_random, workers):
    finals = overnight.all_final()
    th = best_unpinned()
    out = f'{overnight.OUT}/GL_results.jsonl'
    done = {(o['fn'], tuple(o['S'])) for o in overnight.read_jsonl(out)}
    jobs = []
    for i, row in enumerate(csv.DictReader(open(cands_path))):
        fn = row['fn']
        _, k = reopt_top.get_eq(fn)
        S = sorted(int(s.strip()[1:]) for s in row['S'].split(','))
        if (fn, tuple(S)) in done or fn not in finals:
            continue
        jobs.append((finals[fn], S, th.get(fn, finals[fn]['params']), overnight.liks(), n_random,
                     reopt_top.fn_seed(fn + str(S), 80000)))
    overnight.WORKERS = workers
    overnight.log(f'GLOBAL-LOCAL: {len(jobs)} (function, global subset) fits on {workers} workers')
    for n, res in enumerate(overnight.pool_map(work, jobs), 1):
        overnight.append_jsonl(out, res)
        if res.get('status') == 'OK':
            overnight.log(f"    GL {n}/{len(jobs)}: DL {res['DL']:.2f} (ESR {res['DL_esr']:.2f})  global "
                          f"{['a%d' % j for j in res['S']]}={['%.4g' % v for v in res['global_values']]}  {res['fn']}")
        else:
            overnight.log(f"    GL {n}/{len(jobs)}: {res.get('status')}  {res['fn']} S={res['S']}")
    rows = sorted([o for o in overnight.read_jsonl(out) if o.get('status') == 'OK'], key=lambda o: o['DL'])
    for d in (overnight.TABLES, overnight.MIRROR):
        with open(f'{d}/global_local_results.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['DL_global_local', 'DL_ESR_all_local', 'function', 'comp', 'global_params', 'global_values',
                        'nll', 'codelen_local', 'codelen_global', 'ayfeyn'])
            for o in rows:
                w.writerow([f"{o['DL']:.2f}", f"{o['DL_esr']:.2f}", o['fn'], o['comp'],
                            ','.join(f'a{j}' for j in o['S']), ' '.join(f'{v:.5g}' for v in o['global_values']),
                            f"{o['nll']:.2f}", f"{o['codelen_local']:.2f}", f"{o['codelen_global']:.2f}",
                            f"{o['ayfeyn']:.2f}"])
    overnight.log('GLOBAL-LOCAL done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--cands', required=True)
    ap.add_argument('--random', type=int, default=40)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    run(a.cands, a.random, a.workers)
