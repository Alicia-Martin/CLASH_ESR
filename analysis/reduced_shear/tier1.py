"""Tier-1 screen of an ESR function library for the CLASH final run.

Per unique function of one complexity (rows [--start, --stop) of unique_equations_<comp>.txt) and per cluster:
  search  20 random starts |θ| ~ 10^U(-4,4) with random signs (--random); optional --unit starts |θ| ~ 10^U(-1,1);
          optional cheap DIRECT (--direct maxfun per sign pattern, 3 starts, BFGS + Nelder-Mead); optional
          starts from an earlier screen (--prev); pinned-zero sub-models of the best, BFGS at N = 1000;
          then BFGS from every other cluster's best (cross-cluster starts)
  score   the 3 best distinct candidates re-evaluated at N = 5000 (value only); codelen from
          codelen_lite.ClusterModel at that point (Fisher, profile fallback; no snapping)
DL_screen = Σ nll + Σ codelen + min aifeyn over the function's representations (matches_<comp>.txt).
Objective: reduced shear ΔΣ/(1 - f_W Σ/Σ_cr), Σ truncated at --rmax Mpc (default), or --plain ΔΣ.
Writes one json line per function. Run with cwd = analysis/.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import argparse, glob, json, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import esr_lite, esd_fixed, codelen_lite
import bakeoff2 as B

jax.config.update('jax_enable_x64', True)
PLAIN = esr_lite.nll_jax
N_S, N_F = 1000, 5000


def make_nll(eq, lik, lf, rmax):
    x, y, L = lik
    if lf is None:
        return lambda p, N: PLAIN(eq, x, y, L, p, N)
    scr, fw = lf

    def nll(p, N):
        eds = esd_fixed.ExcessSurfaceDensity.calculate(x, eq, params=tuple(p), num_points=N)
        sig = esd_fixed.surface_density(x, eq, params=tuple(p), num_points=N, r_max=rmax)
        kap = fw * sig / scr
        pred = jnp.where(kap < 1, eds / (1 - kap), jnp.inf)
        r = solve_triangular(L, pred - y, lower=True)
        return 0.5 * jnp.sum(r ** 2)
    return nll


def value(nll, p, N):
    try:
        v = float(nll([jnp.asarray(q) for q in p], N))
    except Exception:
        return np.inf
    return v if np.isfinite(v) else np.inf


def codelen(eq, k, lik, nll, p):
    esr_lite.nll_jax = lambda eq_, x_, y_, L_, q, N: nll([q[i] for i in range(k)], N)
    try:
        c = float(codelen_lite.ClusterModel(eq, k, lik, N_F).codelen(np.asarray(p, float)))
    except Exception:
        c = np.inf
    finally:
        esr_lite.nll_jax = PLAIN
    return c if np.isfinite(c) else np.inf


def search_unit(ob, k, rng, n):
    """starts with |θ| ~ 10^U(-1,1): exponent parameters drawn from 10^U(-4,4) mostly overflow, so BFGS never moves"""
    out = []
    for _ in range(n):
        p = B.bfgs(ob.fg, 10 ** rng.uniform(-1, 1, k) * rng.choice([-1, 1], k))
        out.append((ob(p), p))
    return out


def screen(fn, liks, lfs, rmax, n_random, seed, n_unit=0, direct=0, prev=None):
    eq, k = esr_lite.get_eq_numpy(fn)
    nlls = [make_nll(eq, lik, lf, rmax) for lik, lf in zip(liks, lfs)]
    if k == 0:
        v = [value(nll, [], N_F) for nll in nlls]
        return k, v, [0.0] * len(v), [[] for _ in v], 0
    rng = np.random.default_rng(seed)
    rng_u = np.random.default_rng([seed, 1])   # separate stream: --unit 0 reproduces earlier runs exactly
    obs = [B.Obj(nll, k, N_S) for nll in nlls]
    cands = []
    for ci, ob in enumerate(obs):
        c = B.search_random(ob, k, rng, n_random)
        if n_unit:
            c += search_unit(ob, k, rng_u, n_unit)
        if direct:   # cheap DIRECT on log10|θ| per sign pattern, 3 best distinct starts, BFGS + Nelder-Mead
            c += B.search_direct(ob, k, types.SimpleNamespace(maxfun=direct, nstarts=3, nm='always'),
                                 {'nm_runs': 0, 'nm_wins': 0})
        if prev is not None and prev[ci] is not None:   # an earlier screen's best point for this cluster
            q = np.asarray(prev[ci], float)
            qb = B.bfgs(ob.fg, q)
            c += [(ob(q), q), (ob(qb), qb)]
        fin = [t for t in c if t[0] < B.BAD / 10]
        c += B.pinned(ob, k, min(fin or c, key=lambda t: t[0])[1])
        cands.append(c)
    bests = [min(c, key=lambda t: t[0])[1] for c in cands]
    for i, ob in enumerate(obs):
        for j, b in enumerate(bests):
            if j != i:
                p = B.bfgs(ob.fg, b)
                cands[i].append((ob(p), p))
    vs, cls, ps = [], [], []
    for lik, nll, c in zip(liks, nlls, cands):
        cs = sorted((t for t in c if t[0] < B.BAD / 10), key=lambda t: t[0])
        dist = []
        for v, p in cs:
            if all(np.max(np.abs(p - q) / (np.abs(q) + 1e-8)) > 1e-3 for _, q in dist):
                dist.append((v, p))
            if len(dist) == 3:
                break
        best = min(((value(nll, list(p), N_F), p) for _, p in dist), key=lambda t: t[0], default=(np.inf, None))
        vs.append(best[0])
        ps.append([float(q) for q in best[1]] if best[1] is not None else None)
        cls.append(codelen(eq, k, lik, nll, best[1]) if np.isfinite(best[0]) else np.inf)
    return k, vs, cls, ps, int(sum(ob.n for ob in obs))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True, help='.../function_library/core_maths')
    ap.add_argument('--comp', type=int, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int, default=None)
    ap.add_argument('--random', type=int, default=20)
    ap.add_argument('--unit', type=int, default=0, help='extra starts with |θ| ~ 10^U(-1,1)')
    ap.add_argument('--direct', type=int, default=0, help='DIRECT maxfun per sign pattern (0: off)')
    ap.add_argument('--prev', default=None, help='glob of earlier tier-1 jsonl: their best points become starts')
    ap.add_argument('--min-k', type=int, default=0, help='with --prev: functions with fewer params are copied over')
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = f'{a.lib}/compl_{a.comp}'
    uniq = open(f'{d}/unique_equations_{a.comp}.txt').read().splitlines()
    if os.path.exists(f'{d}/aifeyn_unique_{a.comp}.txt'):   # precomputed min over representations
        aif = np.loadtxt(f'{d}/aifeyn_unique_{a.comp}.txt')
    else:
        m = np.loadtxt(f'{d}/matches_{a.comp}.txt').astype(int)
        aif = np.full(len(uniq), np.inf)
        np.minimum.at(aif, m, np.loadtxt(f'{d}/aifeyn_{a.comp}.txt'))
    names = open(f'{B.DATA}/cluster_names.txt').read().split()
    liks = [esr_lite.load_likelihood(n) for n in names]
    lfs = [None] * len(names) if a.plain else B.lensing_factors(names)
    prev = {}
    if a.prev:
        for f in sorted(glob.glob(a.prev)):
            for l in open(f):
                r = json.loads(l)
                if r['comp'] == a.comp and r.get('params'):
                    prev[r['idx']] = r
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['idx'] for l in open(a.out)}
    for i in range(a.start, min(a.stop or len(uniq), len(uniq))):
        if i in done:
            continue
        t0 = time.time()
        if not np.isfinite(aif[i]):   # no generated tree maps to it, so ESR never scores it
            continue
        if a.prev and i in prev and prev[i]['k'] < a.min_k:
            with open(a.out, 'a') as f:
                f.write(json.dumps({**prev[i], 'carried': True}) + '\n')
            continue
        try:
            k, vs, cls, ps, nfev = screen(uniq[i], liks, lfs, a.rmax, a.random, 1000 * a.comp + i, a.unit, a.direct,
                                         prev.get(i, {}).get('params') if a.prev else None)
            nll, cl = float(np.sum(vs)), float(np.sum(cls))
        except Exception as e:
            k, vs, cls, ps, nfev, nll, cl = -1, [], [], [], 0, np.inf, np.inf
        dl = nll + cl + aif[i] if np.isfinite(nll + cl) else np.inf
        rec = {'comp': a.comp, 'idx': i, 'fn': uniq[i], 'k': k, 'aifeyn': float(aif[i]), 'nll': nll, 'codelen': cl,
               'DL': float(dl), 'nll_c': vs, 'codelen_c': cls, 'params': ps, 'nfev': nfev,
               'seconds': time.time() - t0, 'objective': 'plain' if a.plain else f'rs_rmax{a.rmax:g}', 'unit': a.unit,
               'direct': a.direct, 'random': a.random, 'prev': a.prev}
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
