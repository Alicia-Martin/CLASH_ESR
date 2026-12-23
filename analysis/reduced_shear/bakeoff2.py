"""Optimiser bake-off, round 2: configurable fast variants of DIRECT + cross-cluster + pinned zeros.

Per cluster (search at N = --nsearch):
  DIRECT     per sign pattern over log10|θ| in [-6, 10], --maxfun evaluations each (0 = skip DIRECT)
  starts     --nstarts best distinct DIRECT points (0 = MIGHTEE's full start set)
  polish     BFGS in log10|θ| coordinates; Nelder-Mead --nm always | fallback (only when BFGS ends
             invalid or no better than its start) | never
  random     --random extra starts, |θ| ~ 10^U(-4,4) with random signs, BFGS
  pin        --pin: pinned-zero sub-models (one pinned, or one left free) refit by BFGS from the best
After all clusters: --xc adds BFGS from every other cluster's best. Common finish: finish().
Objective: plain ΔΣ, or --rs reduced shear ΔΣ/(1 - f_W Σ/Σ_cr) with Σ truncated at --rmax Mpc.
Run with cwd = analysis/.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import argparse, csv, itertools, json, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from scipy.optimize import minimize, direct as scipy_direct
import esr_lite, esd_fixed

jax.config.update('jax_enable_x64', True)
N_B, N_V = 5000, 20000
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = f'{REPO}/data/CLASH_fixed_cosmo'
BAD = 1e30


def make_nll(eq, lik, lf, rmax):
    x, y, L = lik
    if lf is None:
        return lambda p, N: esr_lite.nll_jax(eq, x, y, L, p, N)
    scr, fw = lf

    def nll(p, N):
        eds = esd_fixed.ExcessSurfaceDensity.calculate(x, eq, params=tuple(p), num_points=N)
        sig = esd_fixed.surface_density(x, eq, params=tuple(p), num_points=N, r_max=rmax)
        kap = fw * sig / scr
        pred = jnp.where(kap < 1, eds / (1 - kap), jnp.inf)
        r = solve_triangular(L, pred - y, lower=True)
        return 0.5 * jnp.sum(r ** 2)
    return nll


def lensing_factors(names):
    d = DATA
    fw = {r['cluster']: float(r['f_W']) for r in csv.DictReader(open(f'{d}/umetsu2014_table3.csv'))}
    out = []
    for n in names:
        e = np.genfromtxt(f'{d}/{n}_ESD.csv', delimiter=',', names=True)
        e = e[~np.isnan(e['ESD'])]
        ratio = e['ESD'] / e['gt']
        out.append((float(np.median(ratio[np.isfinite(ratio)])), fw[n]))
    return out


class Obj:
    def __init__(self, nll, k, N):
        self.f = jax.jit(lambda p: nll([p[i] for i in range(k)], N))
        self.vg = jax.jit(jax.value_and_grad(lambda p: nll([p[i] for i in range(k)], N)))
        self.n = 0

    def __call__(self, p):
        self.n += 1
        try:
            v = float(self.f(jnp.asarray(p, dtype=jnp.float64)))
        except Exception:
            return BAD
        return v if np.isfinite(v) else BAD

    def fg(self, p):
        self.n += 1
        try:
            v, g = self.vg(jnp.asarray(p, dtype=jnp.float64))
            v = float(v)
            g = np.nan_to_num(np.asarray(g, float), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            return BAD, np.zeros(len(p))
        return (v, g) if np.isfinite(v) else (BAD, np.zeros(len(p)))


def bfgs(fg, x0, maxiter=300):
    try:
        return minimize(fg, np.asarray(x0, float), jac=True, method='BFGS',
                        options={'maxiter': maxiter, 'gtol': 1e-6}).x
    except Exception:
        return np.asarray(x0, float)


def diverse(samples, k, delta, min_sep):
    fin = sorted((s for s in samples if s[0] < BAD / 10), key=lambda s: s[0])
    if not fin:
        return []
    pool = [s for s in fin if s[0] <= fin[0][0] + delta]
    sel = []
    for s in pool:
        if all(np.linalg.norm(s[1] - q[1]) >= min_sep for q in sel):
            sel.append(s)
        if len(sel) >= k:
            break
    return sel


def search_direct(ob, k, a, stats):
    samples, per_sign = [], []
    for signs in itertools.product([1.0, -1.0], repeat=k):
        sg = np.array(signs)
        loc = []

        def f(u, sg=sg, loc=loc):
            v = ob(sg * 10.0 ** np.asarray(u))
            loc.append((v, np.array(u, float), sg))
            return v
        r = scipy_direct(f, [(-6.0, 10.0)] * k, maxfun=a.maxfun, maxiter=a.maxfun)
        per_sign.append((float(r.fun), np.asarray(r.x, float), sg))
        samples += loc
    per_sign.sort(key=lambda s: s[0])
    starts = [per_sign[0]]

    def add(s):
        if all(np.linalg.norm(s[1] - q[1]) >= 1e-6 or not np.array_equal(s[2], q[2]) for q in starts):
            starts.append(s)
    if a.nstarts == 0:   # MIGHTEE's full start set
        for s in diverse(samples, 10, 5.0, 1e-6):
            add(s)
        for s in per_sign:
            if s[0] < BAD / 10:
                add(s)
        by = {}
        for s in samples:
            by.setdefault(tuple(s[2]), []).append(s)
        for key in sorted(by, key=lambda kk: min(s[0] for s in by[kk]))[:4]:
            for s in diverse(by[key], 2, 5.0, 1e-6):
                add(s)
    else:                # best distinct points, at least 0.5 decade apart within a sign pattern
        for s in sorted((s for s in samples if s[0] < BAD / 10), key=lambda s: s[0]):
            if len(starts) >= a.nstarts:
                break
            if all(np.linalg.norm(s[1] - q[1]) >= 0.5 or not np.array_equal(s[2], q[2]) for q in starts):
                starts.append(s)
    cands = []
    for v0, u0, sg in starts:
        obu = lambda u, sg=sg: ob(sg * 10.0 ** np.asarray(u))
        fgu = lambda u, sg=sg: (lambda vg: (vg[0], vg[1] * sg * np.log(10) * 10.0 ** u))(ob.fg(sg * 10.0 ** u))
        ub = bfgs(fgu, u0)
        vb = obu(ub)
        best = (vb, ub)
        if a.nm == 'always' or (a.nm == 'fallback' and (vb >= BAD / 10 or vb >= v0 - 1e-9)):
            r = minimize(obu, u0, method='Nelder-Mead', options={'maxiter': 5000})
            if r.fun < vb - 1e-6:
                best = (float(r.fun), r.x)
                stats['nm_wins'] += 1
            stats['nm_runs'] += 1
        cands.append((best[0], sg * 10.0 ** best[1]))
    return cands


def search_random(ob, k, rng, n):
    cands = []
    for _ in range(n):
        p = bfgs(ob.fg, 10 ** rng.uniform(-4, 4, k) * rng.choice([-1, 1], k))
        cands.append((ob(p), p))
    return cands


def pinned(ob, k, best):
    cands = []
    for r in range(1, k):
        for S in itertools.combinations(range(k), r):
            keep = [j for j in range(k) if j not in S]
            q0 = np.array([0.0 if j in S else best[j] for j in range(k)])
            cands.append((ob(q0), q0))
            if r == 1 or len(keep) == 1:
                def fgp(fr, keep=keep):
                    q = np.zeros(k)
                    q[keep] = fr
                    v, g = ob.fg(q)
                    return v, g[keep]
                q1 = np.zeros(k)
                q1[keep] = bfgs(fgp, q0[keep])
                cands.append((ob(q1), q1))
    return cands


def finish(nll, lik, cands):
    def val(p, N):
        try:
            v = float(nll([jnp.asarray(q) for q in p], N))
        except Exception:
            return np.inf
        return v if np.isfinite(v) else np.inf
    k = len(cands[0][1]) if cands else 0
    vgB = jax.jit(jax.value_and_grad(lambda p: nll([p[i] for i in range(k)], N_B)))

    def fgB(p):
        try:
            v, g = vgB(jnp.asarray(p, dtype=jnp.float64))
            v = float(v)
            g = np.nan_to_num(np.asarray(g, float), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            return BAD, np.zeros(len(p))
        return (v, g) if np.isfinite(v) else (BAD, np.zeros(len(p)))
    cs = sorted((c for c in cands if c[0] < BAD / 10), key=lambda c: c[0])
    dist = []
    for v, p in cs:
        if all(np.max(np.abs(p - q) / (np.abs(q) + 1e-8)) > 1e-3 for _, q in dist):
            dist.append((v, p))
        if len(dist) == 5:
            break
    best = (np.inf, None)
    for _, p in dist:
        for q in (np.asarray(p, float), bfgs(fgB, p, 500)):
            v = val(q, N_B)
            if v < best[0] and np.isfinite(val(q, N_V)):
                best = (v, q)
    if best[1] is None:
        return np.inf, None
    obj = lambda p: (lambda v: v if np.isfinite(v) else BAD)(val(p, N_B))
    r = minimize(obj, best[1], method='Nelder-Mead', options={'maxiter': 600, 'maxfev': 600, 'xatol': 1e-10, 'fatol': 1e-10})
    if r.fun < best[0] and np.isfinite(val(r.x, N_V)):
        best = (float(r.fun), r.x)
    return float(best[0]), [float(v) for v in best[1]]


def run(rank, fn, a, names, label):
    rng = np.random.default_rng(rank)
    eq, k = esr_lite.get_eq_numpy(fn)
    liks = [esr_lite.load_likelihood(n) for n in names]
    lfs = lensing_factors(names) if a.rs else [None] * len(names)
    nlls = [make_nll(eq, lik, lf, a.rmax) for lik, lf in zip(liks, lfs)]
    t0 = time.time()
    stats = {'nm_runs': 0, 'nm_wins': 0}
    res = {'rank': rank, 'function': fn, 'k': k, 'method': label, 'clusters': {}}
    obs = [Obj(nll, k, a.nsearch) for nll in nlls]
    cands = [[] for _ in obs]
    if k > 0:
        for c, ob in zip(cands, obs):
            if a.maxfun > 0:
                c += search_direct(ob, k, a, stats)
            if a.random > 0:
                c += search_random(ob, k, rng, a.random)
            if a.pin and c:
                c += pinned(ob, k, min(c, key=lambda t: t[0])[1])
        if a.xc:
            bests = [min(c, key=lambda t: t[0])[1] for c in cands]
            for i, ob in enumerate(obs):
                for j, b in enumerate(bests):
                    if j != i:
                        p = bfgs(ob.fg, b)
                        cands[i].append((ob(p), p))
    t_search = time.time() - t0
    for n, lik, nll, ob, c in zip(names, liks, nlls, obs, cands):
        if k > 0:
            v, p = finish(nll, lik, c)
        else:
            try:
                v = float(nll([], N_B))
            except Exception:
                v = np.inf
            p = []
        res['clusters'][n] = {'nll': v, 'params': p, 'nfev': ob.n}
    res.update(nll=float(sum(c['nll'] for c in res['clusters'].values())),
               nfev=int(sum(c['nfev'] for c in res['clusters'].values())),
               t_search=t_search, seconds=time.time() - t0, **stats)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranks', type=int, nargs='+', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--maxfun', type=int, default=3000)
    ap.add_argument('--nstarts', type=int, default=0)
    ap.add_argument('--nm', choices=('always', 'fallback', 'never'), default='always')
    ap.add_argument('--random', type=int, default=0)
    ap.add_argument('--pin', action='store_true')
    ap.add_argument('--xc', action='store_true')
    ap.add_argument('--nsearch', type=int, default=1000)
    ap.add_argument('--rs', action='store_true')
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--clusters', nargs='*')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    names = a.clusters or open(f'{DATA}/cluster_names.txt').read().split()
    fns = {int(r['rank']): r['function'] for r in csv.DictReader(open(f'{REPO}/analysis/results_final/paper_tables/ranking_no_grid_no_nested_pow.csv'))}
    for rk in a.ranks:
        res = run(rk, fns[rk], a, names, a.label)
        res['args'] = vars(a)
        with open(a.out, 'a') as f:
            f.write(json.dumps(res) + '\n')
        print('done', rk, a.label, round(res['seconds'], 1), flush=True)
