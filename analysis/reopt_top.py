"""Re-optimise the top-K functions (by reported DL, pooled across all complexities in
results_sqrt_grid/) with a much bigger optimisation budget and a finer ESD grid than
the original cluster run.

Per function, per cluster:
  Stage A  (N=N_COARSE): BFGS (jitted jax value_and_grad) from
           - the stored best-fit params (params_compN.pkl),
           - N_JITTER jittered copies of them,
           - N_RANDOM random starts: |p| log-uniform in [1e-4, 1e4], random signs.
  Stage B  (N=N_FINE): the best N_REFINE distinct stage-A solutions + the stored params
           are re-optimised with BFGS; then each parameter is tried pinned to exactly 0
           (nested sub-model, rest refit) and an equally good fit with fewer live
           params wins; then a short Nelder-Mead polish of the winner.
           Only solutions still valid at N_VERIFY are accepted; never returns worse
           than the stored params if those are valid.
  Verify   nll of the winner at N_FINE and N_VERIFY via esr_lite.eval_nll (the
           non-jitted evaluator, which applies esd_fixed's pole/validity checks).

DL_new = nll_verify + stored codelen + stored ayfeyn.  The codelen is NOT recomputed
(that needs match.py's likelihood-integral Sigma + snapping), so DL_new is approximate
whenever the params move a lot -- rerun match.py on the winners for final numbers.

Resumable: one JSON line per finished function in {out}/reopt.jsonl; already-done
functions are skipped on restart.  Adaptive-quadrature cross-check is a separate pass
(reopt_quad_check.py) because quadax is only installed in a different Python.

Usage:  python reopt_top.py [--top 100] [--workers 7] [--random 40]
"""
import os
# One thread per process, set before numpy/jax load (spawned workers inherit os.environ).
# Without this every worker's MKL + XLA pools grab all cores: load average 85 on 8 cores,
# ~10x slowdown (first function took 59 min).
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'

import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time

CLASH = os.path.dirname(os.path.abspath(__file__))
RESULTS = f'{CLASH}/results_sqrt_grid'
FIELDS = ["idx", "function", "DL", "_dup_negloglike", "negloglike", "codelen",
          "ayfeyn", "katz", "a0", "a0_unc", "a1", "a1_unc", "divergence"]

N_COARSE, N_FINE, N_VERIFY = 1000, 5000, 20000
N_JITTER, N_REFINE = 10, 6
BFGS_MAXITER, NM_POLISH = 500, 600
# Stage-A (many random starts) BFGS budget; env-overridable so certify.py can run ~1000
# restarts per cluster cheaply (junk starts don't need gtol=1e-6; winners are refined at
# N_FINE with the full budget). Defaults = the settings every earlier stage used.
STAGEA_MAXITER = int(os.environ.get('REOPT_STAGEA_MAXITER', BFGS_MAXITER))
STAGEA_GTOL = float(os.environ.get('REOPT_STAGEA_GTOL', 1e-6))


def build_pool(comps, top):
    rows = []
    for comp in comps:
        path = f'{RESULTS}/final_{comp}.dat'
        if not os.path.exists(path):
            continue
        for line in open(path):
            parts = line.rstrip('\n').split(';')
            if len(parts) != len(FIELDS):
                continue
            r = dict(zip(FIELDS, parts))
            try:
                DL = float(r['DL'])
            except ValueError:
                continue
            if not (DL == DL) or DL == float('inf'):
                continue
            rows.append({'comp': comp, 'idx': int(r['idx']), 'fn': r['function'], 'DL': DL,
                         'nll': float(r['negloglike']), 'codelen': float(r['codelen']),
                         'ayfeyn': float(r['ayfeyn'])})
    rows.sort(key=lambda r: r['DL'])
    seen, pool = set(), []
    for r in rows:
        if r['fn'] in seen:
            continue
        seen.add(r['fn'])
        pool.append(r)
        if len(pool) == top:
            break
    return pool


def attach_stored_params(pool, nclus):
    by_comp = {}
    for r in pool:
        by_comp.setdefault(r['comp'], []).append(r)
    for comp, rs in by_comp.items():
        p = pickle.load(open(f'{RESULTS}/params_comp{comp}.pkl', 'rb'))
        for r in rs:
            r['p_stored'] = [[float(p[f'a{j}'][r['idx'], c]) for j in range(4)] for c in range(nclus)]
        del p


def fn_seed(fn, offset=0):
    """Deterministic per-function RNG seed (independent of job order / resumes)."""
    import zlib
    return offset + zlib.crc32(fn.encode()) % 1_000_000


def get_eq(fn, max_param=6):
    """esr_lite.get_eq_numpy, but for up to max_param parameters (standard profiles like
    DC14 use a0..a4; esr_lite stops at a3) and with exp available (Einasto)."""
    import sympy
    import esr_lite
    fcn = fn.replace("'", '')
    k = esr_lite.count_params(fcn, max_param)
    syms = list(sympy.symbols([f'a{i}' for i in range(max_param)], real=True))
    loc = dict(esr_lite.SYMPIFY_LOCALS)
    loc.update({f'a{i}': s for i, s in enumerate(syms)})
    loc['exp'] = sympy.exp
    eq = sympy.sympify(fcn, locals=loc)
    return sympy.lambdify([esr_lite.x] + syms[:k], eq, modules=["jax"]), k


# ---------------------------------------------------------------- worker side
def _init_worker():
    sys.path.insert(0, CLASH)


def _fit_cluster(eq, k, lik, p_stored, n_random, rng):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    import esr_lite

    x, y, L = lik
    vg = {N: jax.jit(jax.value_and_grad(lambda q, N=N: esr_lite.nll_jax(eq, x, y, L, q, N)))
          for N in (N_COARSE, N_FINE)}

    def fg(q, N):
        try:
            v, g = vg[N](jnp.array(q))
            v = float(v)
            g = np.nan_to_num(np.array(g), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            return 1e12, np.zeros(k)
        if not np.isfinite(v):
            return 1e12, np.zeros(k)
        return v, g

    def bfgs(q0, N, maxiter=BFGS_MAXITER, gtol=1e-6):
        try:
            res = minimize(fg, np.array(q0, float), args=(N,), jac=True, method='BFGS',
                           options={'maxiter': maxiter, 'gtol': gtol})
            return list(res.x)
        except Exception:
            return list(q0)

    def score(q, N):  # validity-checked evaluator, used for every accept/reject decision
        return esr_lite.eval_nll(eq, x, y, L, list(q), N)

    p0 = list(p_stored[:k])
    starts = [p0]
    for _ in range(N_JITTER):
        starts.append([v * (1 + 0.3 * rng.standard_normal()) if v != 0 else rng.standard_normal()
                       for v in p0])
    for _ in range(n_random):
        starts.append(list(10 ** rng.uniform(-4, 4, k) * rng.choice([-1, 1], k)))

    # Stage-A starts are ranked with the jitted value (same likelihood; invalid -> 1e12):
    # the non-jitted validity-checked score costs ~50 ms/call, i.e. ~50 s per cluster at
    # 1000 restarts. Validity is still enforced on every accepted candidate (accept()).
    stage_a = []
    for s in starts:
        q = bfgs(s, N_COARSE, STAGEA_MAXITER, STAGEA_GTOL)
        v = fg(q, N_COARSE)[0]
        stage_a.append((v if v < 1e12 else np.inf, q))
    stage_a.sort(key=lambda t: t[0])

    cands, vals = [p0], []
    for v, q in stage_a:
        if not np.isfinite(v):
            break
        if all(abs(v - u) > 1e-3 for u in vals):
            cands.append(q)
            vals.append(v)
        if len(cands) > N_REFINE:
            break

    # Accept only solutions that are also valid at N_VERIFY: e.g. a tiny negative
    # additive constant (a2=-1.6e-7) makes rho<0 beyond ~13 Mpc, which N_FINE never
    # samples but the validity check catches at N_VERIFY.
    def accept(q):
        v = score(q, N_FINE)
        return v if np.isfinite(score(q, N_VERIFY)) else np.inf

    stored_fine = score(p0, N_FINE)
    best_v, best_q = accept(p0), p0
    for c in cands:
        q = bfgs(c, N_FINE)
        v = accept(q)
        if v < best_v:
            best_v, best_q = v, q

    # Nested sub-models: each parameter pinned to exactly 0, the rest refit. A term
    # the data don't need (e.g. an additive constant) should be 0, not a tiny value.
    if k > 1:
        for j in range(k):
            def pin(free, j=j):
                return list(free[:j]) + [0.0] + list(free[j:])

            def fg_pinned(free, N):
                v, g = fg(pin(free), N)
                return v, np.delete(g, j)

            for c in [best_q] + cands[:2]:
                free0 = np.delete(np.array(c, float), j)
                try:
                    res = minimize(fg_pinned, free0, args=(N_FINE,), jac=True, method='BFGS',
                                   options={'maxiter': BFGS_MAXITER, 'gtol': 1e-6})
                    q = pin(res.x)
                except Exception:
                    continue
                v = accept(q)
                if v < best_v - 1e-6 or (v <= best_v + 1e-3 and np.isfinite(v)
                                         and sum(u == 0 for u in q) > sum(u == 0 for u in best_q)):
                    best_v, best_q = v, q  # equal fit with fewer live params wins

    # Derivative-free polish of the winner only (catches BFGS stalls, cf. esr_lite's
    # a0/x+a1 case), keeping any pinned zeros pinned.
    live = [j for j in range(k) if best_q[j] != 0]
    if live:
        def put(free):
            q = list(best_q)
            for j, v in zip(live, free):
                q[j] = v
            return q
        try:
            res = minimize(lambda f: fg(put(f), N_FINE)[0], np.array([best_q[j] for j in live]),
                           method='Nelder-Mead', options={'maxiter': NM_POLISH, 'maxfev': NM_POLISH,
                                                          'xatol': 1e-10, 'fatol': 1e-8})
            q = put(res.x)
            v = accept(q)
            if v < best_v:
                best_v, best_q = v, q
        except Exception:
            pass
    return {'nll_stored_fine': stored_fine, 'nll_fine': best_v,
            'nll_verify': score(best_q, N_VERIFY), 'nll_coarse_best': stage_a[0][0],
            'p': [float(v) for v in best_q]}


def work(args):
    row, liks, n_random, seed = args
    import numpy as np
    import esr_lite
    t0 = time.time()
    eq, k = get_eq(row['fn'])
    rng = np.random.default_rng(seed)
    per = [_fit_cluster(eq, k, liks[c], row['p_stored'][c], n_random, rng) for c in range(len(liks))]
    out = {key: row[key] for key in ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn')}
    for key in ('nll_stored_fine', 'nll_fine', 'nll_verify', 'nll_coarse_best'):
        out[key] = float(sum(p[key] for p in per))
    out['DL_new'] = out['nll_verify'] + row['codelen'] + row['ayfeyn']
    out['params'] = [p['p'] for p in per]
    out['per_cluster_nll'] = [p['nll_verify'] for p in per]
    out['per_cluster_nll_fine'] = [p['nll_fine'] for p in per]
    out['k'] = k
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--top', type=int, default=100)
    ap.add_argument('--comps', default='1,2,3,4,5,6,7,8,9,10')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument('--random', type=int, default=40, help='random starts per cluster (stage A)')
    ap.add_argument('--out', default=f'{RESULTS}/reopt_top')
    args = ap.parse_args()

    sys.path.insert(0, CLASH)
    import esr_lite
    import numpy as np

    os.makedirs(args.out, exist_ok=True)
    out_path = f'{args.out}/reopt.jsonl'
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['fn'] for l in open(out_path) if l.strip()}

    names = open(f'{CLASH}/cluster_names.txt').read().splitlines()
    liks = [tuple(np.asarray(a) for a in esr_lite.load_likelihood(n)) for n in names]
    pool = build_pool([int(c) for c in args.comps.split(',')], args.top)
    todo = [r for r in pool if r['fn'] not in done]
    print(f'pool {len(pool)} functions; {len(done)} already done; running {len(todo)} '
          f'on {args.workers} workers', flush=True)
    attach_stored_params(todo, len(names))

    jobs = [(r, liks, args.random, fn_seed(r['fn'])) for r in todo]
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init_worker) as pool_, open(out_path, 'a') as f:
        for n, res in enumerate(pool_.imap_unordered(work, jobs), 1):
            f.write(json.dumps(res) + '\n')
            f.flush()
            print(f"[{n}/{len(jobs)}] comp {res['comp']:2d}  DL {res['DL']:8.2f} -> {res['DL_new']:8.2f}  "
                  f"nll {res['nll']:8.2f} -> {res['nll_verify']:8.2f} (stored@{N_FINE}: "
                  f"{res['nll_stored_fine']:.2f})  {res['seconds']:.0f}s  {res['fn']}", flush=True)


if __name__ == '__main__':
    main()
