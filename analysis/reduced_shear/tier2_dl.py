"""Tier-2 refit that also chooses each cluster's fit by the lowest snapped DL term (nll + codelen), not only the lowest nll.

Search exactly as tier2.py (same starts and seeds). Then, per cluster:
  nllsel  bakeoff2.finish (the ESR convention: lowest nll, then score), as tier2.py
  pool    nllsel's point, the 5 best distinct candidates by nll, and for each pattern of exact zeros among the
          candidates (bakeoff2.pinned) the best candidate with that pattern
  refine  BFGS at N = 5000 with the zeros held, valid at N = 20000
  dlsel   the pool member with the lowest nll + codelen after the ESR snapping (codelen_lite.best_description rule),
          then a Nelder-Mead polish (zeros held), kept if it lowers nll + codelen
  dlfin   as dlsel, but with every Δ taken at the final (snapped) parameters. ESR keeps the Δ measured before snapping,
          and dlsel can exploit that: the same snapped fit costs less when reached from a point with a wider Δ
All three choices are recorded, with κ_max = max f_W Σ/Σ_cr at the data radii (Σ truncated at --rmax) for each.
The objective (reduced shear, κ < 1 wall, --rmax) is tier2.py's, with two repairs:
  poles   a fit is invalid if its density is < -1e-8 or has a pole anywhere on 1e-9 < r < 1e4 Mpc (pole_free). tier2.py only
          checks r > 1e-6 Mpc, the floor of the integrals, so e.g. 1/(x(a1 + x)) with a1 = -9.8e-7 passed.
  NaN     where jax's gradient or Hessian diagonal is not finite (|a|^x overflows at large x), central differences of the
          objective replace those elements. Before, the gradient was set to 0 (BFGS stopped) and σ came from the 68% profile
          interval. That interval is still used where the curvature is finite and <= 0, as in ESR's match.py.
Run with cwd = analysis/:

    python tier2_dl.py --lib .../core_maths --tasks tasks.txt --screen 'tier1/c{comp}_rs/*.jsonl' --outdir out
With SLURM_ARRAY_TASK_ID set, runs task lines (ID-1)*chunk ... ID*chunk-1 and writes outdir/t2_NNNN.jsonl.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import argparse, glob, itertools, json, math, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
import esr_lite, codelen_lite, esd_fixed
import bakeoff2 as B
import tier1 as T
import tier2 as T2

N_S, N_F, N_V = T2.N_S, T2.N_F, T2.N_V
PROBE = np.geomspace(1e-9, 1e4, 2601)   # 200 per decade; density at r < ~1e-9 cannot affect the integrals
DLNR = np.log(PROBE[1] / PROBE[0])


def pole_free(eq, p):
    """False if the density is negative or has a pole on PROBE. Pole of either parity: |dlnρ/dlnr| > 20 rising and then
    falling within 4 points (2%); ρ < 1e-8 is ignored, as in esd_fixed.check_density"""
    v = jnp.broadcast_to(eq(jnp.asarray(PROBE), *[jax.lax.stop_gradient(jnp.asarray(q, dtype=jnp.float64)) for q in p]),
                         PROBE.shape)
    s = jnp.diff(jnp.log(jnp.clip(v, 1e-8, 1e300))) / DLNR
    up, dn = s > 20, s < -20
    peak = sum(jnp.any(up[:-i] & dn[i:]) for i in range(1, 5)) > 0
    return ~(jnp.any(v < -1e-8) | peak)


def make_nll(eq, lik, lf, rmax):
    nll = T.make_nll(eq, lik, lf, rmax)
    fin = lambda p: jnp.all(jnp.isfinite(jnp.stack([jnp.asarray(q, dtype=jnp.float64) for q in p]))) if len(p) else True  # noqa: E731
    return lambda p, N: jnp.where(pole_free(eq, p) & fin(p), nll(p, N), jnp.inf)


def fd_grad(fb, p, js):
    """central differences of the batched objective fb for the parameters js; 0 where a neighbour is invalid or p_j = 0"""
    p, k = np.asarray(p, float), len(p)
    h = 1e-5 * np.abs(p)
    Q = np.concatenate([p + np.diag(h), p - np.diag(h)])
    v = np.asarray(fb(jnp.asarray(Q)))
    with np.errstate(all='ignore'):
        g = (v[:k] - v[k:]) / (2 * h)
    return {j: float(g[j]) if np.isfinite(g[j]) else 0.0 for j in js}


def fd_curv(fb, p, j):
    """4th-order ∂²fb/∂p_j², step 1e-3 |p_j|, cut to σ/20 if that is smaller and by 10 if a neighbour is invalid"""
    p, e = np.asarray(p, float), np.arange(len(p)) == j
    h, F = 1e-3 * abs(p[j]), np.nan
    for _ in range(8):
        v = np.asarray(fb(jnp.asarray(p + h * np.outer([-2, -1, 0, 1, 2], e))))
        if not np.all(np.isfinite(v)):
            h /= 10
            continue
        F = float(np.dot([-1, 16, -30, 16, -1], v) / (12 * h * h))
        if not F > 0 or h * math.sqrt(F) <= 0.1:
            break
        h = 0.05 / math.sqrt(F)
    return F


class Obj(B.Obj):
    """bakeoff2.Obj with non-finite gradient elements from central differences"""

    def __init__(self, nll, k, N):
        super().__init__(nll, k, N)
        self.fb, self.nfd = jax.jit(jax.vmap(lambda p: nll([p[i] for i in range(k)], N))), 0

    def fg(self, p):
        self.n += 1
        try:
            v, g = self.vg(jnp.asarray(p, dtype=jnp.float64))
            v, g = float(v), np.array(g, float)
        except Exception:
            return B.BAD, np.zeros(len(p))
        if not np.isfinite(v):
            return B.BAD, np.zeros(len(p))
        js = np.flatnonzero(~np.isfinite(g))
        if len(js):
            self.nfd += 1
            for j, d in fd_grad(self.fb, p, js).items():
                g[j] = d
        return v, g


class Model(codelen_lite.ClusterModel):
    """codelen_lite.ClusterModel on an objective nll(p, N): compiled once per cluster, reused for every candidate"""

    def __init__(self, nll, k, N):
        f = lambda q: nll([q[i] for i in range(k)], N)  # noqa: E731
        self.k, self.N = k, N
        self._f, self._vf, self._h = jax.jit(f), jax.jit(jax.vmap(f)), jax.jit(jax.hessian(f))
        self.nfd = 0

    def fisher_diag(self, q):
        F = np.array(super().fisher_diag(q), float)
        for j in np.flatnonzero(~np.isfinite(F) & (np.asarray(q, float) != 0)):
            F[j] = fd_curv(self._vf, q, j)
            self.nfd += 1
        return F


def describe(model, nll, k, p):
    """codelen_lite.best_description (ESR snapping at p) with a prebuilt model"""
    p = [float(v) for v in p[:k]]
    _, det = model.codelen(p, return_details=True)
    unresolved = [j for j, d in det.items() if not d['delta'] < abs(p[j])]

    def total(q):
        if not np.isfinite(T.value(nll, q, N_V)):
            return np.inf, np.inf, np.inf
        v = T.value(nll, q, N_F)
        if not np.isfinite(v):
            return np.inf, np.inf, np.inf
        cl = sum(math.log(2.0) + math.log(abs(p[j]) / det[j]['delta']) for j in det if q[j] != 0)
        return v + cl, v, cl

    bt, bn, bc = total(p)
    best = {'nll': bn, 'codelen': bc, 'params': p, 'pinned': []}
    for r in range(1, len(unresolved) + 1):
        for S in itertools.combinations(unresolved, r):
            q = [0.0 if j in S else p[j] for j in range(k)]
            t, v, cl = total(q)
            if t < bt - 1e-8:
                bt, best = t, {'nll': v, 'codelen': cl, 'params': q, 'pinned': list(S)}
    best['total'] = bt
    return best


def at_final(model, d):
    """d with its code length evaluated at its own (snapped) parameters"""
    if not d['pinned'] or not np.isfinite(d['total']):
        return d
    c = float(model.codelen(d['params']))
    return {**d, 'codelen': c, 'total': d['nll'] + c}


def held(p):
    p = np.asarray(p, float)
    return p, np.flatnonzero(p != 0)


def refine(nll, vg, p):
    """the better valid point of p and its BFGS refit at N_F with exact zeros held, or None"""
    p, keep = held(p)
    q = p.copy()
    if len(keep):
        def fg(fr):
            x = p.copy()
            x[keep] = fr
            v, g = vg(x)
            return v, g[keep]
        q[keep] = B.bfgs(fg, p[keep], 500)
    best = None
    for c in (p, q):
        v = T.value(nll, list(c), N_F)
        if np.isfinite(v) and np.isfinite(T.value(nll, list(c), N_V)) and (best is None or v < best[0]):
            best = (v, c)
    return best


def polish(nll, p):
    p, keep = held(p)
    if not len(keep):
        return p

    def obj(fr):
        x = p.copy()
        x[keep] = fr
        v = T.value(nll, list(x), N_F)
        return v if np.isfinite(v) else B.BAD
    r = minimize(obj, p[keep], method='Nelder-Mead',
                 options={'maxiter': 600, 'maxfev': 600, 'xatol': 1e-10, 'fatol': 1e-10})
    x = p.copy()
    x[keep] = r.x
    return x if r.fun < obj(p[keep]) and np.isfinite(T.value(nll, list(x), N_V)) else p


def kappa_max(eq, lik, lf, p, rmax):
    if lf is None or p is None:
        return None
    try:
        sig = np.asarray(esd_fixed.surface_density(lik[0], eq, params=tuple(float(v) for v in p), num_points=N_F,
                                                   r_max=rmax))
        return float(np.max(lf[1] * sig / lf[0]))
    except Exception:
        return None


def pool_of(cands, n=5):
    cs = sorted((c for c in cands if c[0] < B.BAD / 10), key=lambda c: c[0])
    dist, pats = [], {}
    for v, p in cs:
        p = np.asarray(p, float)
        if len(dist) < n and all(np.max(np.abs(p - q) / (np.abs(q) + 1e-8)) > 1e-3 for _, q in dist):
            dist.append((f'dist{len(dist)}', p))
        z = tuple(int(j) for j in np.flatnonzero(p == 0))
        if z and z not in pats:
            pats[z] = (f'pin{list(z)}', p)
    return dist + list(pats.values())


def search(eq, k, nlls, screen_params, a, seed):
    """tier2.refit's search (with this module's Obj)"""
    rng, rng_u = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    da = types.SimpleNamespace(maxfun=a.maxfun, nstarts=0, nm='always')
    stats = {'nm_runs': 0, 'nm_wins': 0}
    obs = [Obj(nll, k, N_S) for nll in nlls]
    cands = []
    for ci, ob in enumerate(obs):
        c = B.search_direct(ob, k, da, stats) if a.maxfun > 0 else []
        c += B.search_random(ob, k, rng, a.random)
        c += T.search_unit(ob, k, rng_u, a.unit)
        sp = screen_params[ci] if screen_params else None
        if sp is not None:
            p = B.bfgs(ob.fg, np.asarray(sp, float))
            c += [(ob(np.asarray(sp, float)), np.asarray(sp, float)), (ob(p), p)]
        fin = [t for t in c if t[0] < B.BAD / 10]
        if fin:
            c += B.pinned(ob, k, min(fin, key=lambda t: t[0])[1])
        cands.append(c)
    bests = [min(c, key=lambda t: t[0])[1] for c in cands]
    for i, ob in enumerate(obs):
        for j, b in enumerate(bests):
            if j != i:
                p = B.bfgs(ob.fg, b)
                cands[i].append((ob(p), p))
    stats['fd_grads'] = int(sum(ob.nfd for ob in obs))
    return cands, int(sum(ob.n for ob in obs)), stats


def finish_cluster(eq, k, lik, lf, nll, cands, a):
    ob = Obj(nll, k, N_F)
    vg = ob.fg
    bad = {'nll': np.inf, 'codelen': np.inf, 'params': None, 'pinned': [], 'total': np.inf}
    model = Model(nll, k, N_F)
    _, pn = B.finish(nll, lik, cands)
    if pn is None:   # its 5 best candidates are all invalid at N_F: lowest valid nll among the 40 best
        rs = [r for r in (refine(nll, vg, p) for _, p in pool_of(cands, 40)) if r is not None]
        pn = [float(v) for v in min(rs, key=lambda r: r[0])[1]] if rs else None
    if pn is not None:
        n0 = ob.nfd
        vg(np.asarray(pn, float))
        if ob.nfd > n0:   # B.finish zeroes non-finite gradients, so its BFGS stood still here
            r = refine(nll, vg, pn)
            pn = [float(v) for v in r[1]] if r is not None else pn
    nsel = describe(model, nll, k, pn) if pn is not None else dict(bad)
    if a.check and pn is not None and model.nfd == 0:
        ref = T2.score(eq, k, lik, nll, pn)
        assert abs(ref['nll'] - nsel['nll']) < 1e-9 and abs(ref['codelen'] - nsel['codelen']) < 1e-9, (ref, nsel)
    best, src = nsel, 'nllsel'
    fbest, fsrc = at_final(model, nsel), 'nllsel'
    for lab, p in pool_of(cands):
        r = refine(nll, vg, p)
        if r is None:
            continue
        d = describe(model, nll, k, r[1])
        if d['total'] < best['total'] - 1e-8:
            best, src = d, lab
        d = at_final(model, d)
        if d['total'] < fbest['total'] - 1e-8:
            fbest, fsrc = d, lab
    if src != 'nllsel':
        q = polish(nll, best['params'])
        d = describe(model, nll, k, q)
        if d['total'] < best['total'] - 1e-8:
            best = d
    if fsrc != 'nllsel':
        d = at_final(model, describe(model, nll, k, polish(nll, fbest['params'])))
        if d['total'] < fbest['total'] - 1e-8:
            fbest = d
    out = {}
    for key, d, s in (('nllsel', nsel, 'nllsel'), ('dlsel', best, src), ('dlfin', fbest, fsrc)):
        out[key] = {'nll': float(d['nll']), 'codelen': float(d['codelen']),
                    'params': None if d['params'] is None else [float(v) for v in d['params']],
                    'pinned': [int(j) for j in d['pinned']], 'source': s,
                    'kappa_max': kappa_max(eq, lik, lf, d['params'], a.rmax), 'fd': bool(model.nfd)}
    return out


def load_screen(pattern, tasks):
    sc = {}
    for comp in sorted({c for c, _ in tasks}):
        want = [f'"comp": {comp}, "idx": {i},' for c, i in tasks if c == comp]
        for f in sorted(glob.glob(pattern.format(comp=comp))):
            for l in open(f):
                if any(w in l[:60] for w in want):
                    r = json.loads(l)
                    if (r['comp'], r['idx']) in tasks:
                        sc[(r['comp'], r['idx'])] = r
    return sc


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--tasks', required=True, help='file of "comp idx" lines')
    ap.add_argument('--screen', default=None, help="tier-1 jsonl glob with {comp}, e.g. 'tier1/c{comp}_rs/*.jsonl'")
    ap.add_argument('--chunk', type=int, default=1)
    ap.add_argument('--maxfun', type=int, default=3000)
    ap.add_argument('--random', type=int, default=20)
    ap.add_argument('--unit', type=int, default=5)
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--check', action='store_true', help='assert describe() == tier2.score at the nllsel point')
    ap.add_argument('--outdir', required=True)
    a = ap.parse_args()
    lines = [tuple(map(int, l.split())) for l in open(a.tasks) if l.strip()]
    t = int(os.environ.get('SLURM_ARRAY_TASK_ID', '1')) - 1
    tasks = lines[t * a.chunk:(t + 1) * a.chunk]
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, f't2_{t:04d}.jsonl')
    sc = load_screen(a.screen, set(tasks)) if a.screen else {}
    names = open(f'{B.DATA}/cluster_names.txt').read().split()
    liks = [esr_lite.load_likelihood(n) for n in names]
    lfs = B.lensing_factors(names)
    done = {(json.loads(l)['comp'], json.loads(l)['idx']) for l in open(out)} if os.path.exists(out) else set()
    for comp, i in tasks:
        if (comp, i) in done:
            continue
        fn = open(f'{a.lib}/compl_{comp}/unique_equations_{comp}.txt').read().splitlines()[i]
        aif = float(np.loadtxt(f'{a.lib}/compl_{comp}/aifeyn_unique_{comp}.txt')[i])
        t0, s = time.time(), sc.get((comp, i))
        eq, k = esr_lite.get_eq_numpy(fn)
        nlls = [make_nll(eq, lik, None if a.plain else lf, a.rmax) for lik, lf in zip(liks, lfs)]
        try:
            if k == 0:
                res = []
                for lik, lf, nll in zip(liks, lfs, nlls):
                    v = T.value(nll, [], N_F) if np.isfinite(T.value(nll, [], N_V)) else np.inf
                    d = {'nll': v, 'codelen': 0.0, 'params': [], 'pinned': [], 'source': 'k0',
                         'kappa_max': kappa_max(eq, lik, lf, [], a.rmax)}
                    res.append({'nllsel': d, 'dlsel': d, 'dlfin': d})
                nfev, stats = 0, {}
            else:
                cands, nfev, stats = search(eq, k, nlls, s['params'] if s else None, a, 1000 * comp + i)
                res = [finish_cluster(eq, k, lik, lf, nll, c, a) for lik, lf, nll, c in zip(liks, lfs, nlls, cands)]
        except Exception as e:
            res, nfev, stats = [], 0, {'error': repr(e)[:300]}
        rec = {'comp': comp, 'idx': i, 'fn': fn, 'k': int(k), 'aifeyn': aif,
               'objective': 'plain' if a.plain else f'rs_rmax{a.rmax:g}', 'screen_DL': s['DL'] if s else None}
        for key in ('nllsel', 'dlsel', 'dlfin'):
            n = float(sum(r[key]['nll'] for r in res)) if res else np.inf
            c = float(sum(r[key]['codelen'] for r in res)) if res else np.inf
            rec[key] = {'nll': n, 'codelen': c, 'DL': n + c + aif if np.isfinite(n + c) else np.inf}
        rec.update({'clusters': dict(zip(names, res)), 'nfev': nfev, 'seconds': time.time() - t0,
                    'args': {kk: vars(a)[kk] for kk in ('maxfun', 'random', 'unit', 'rmax')}, **stats})
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('done', comp, i, round(rec['seconds'], 1), round(rec['nllsel']['DL'], 2), round(rec['dlsel']['DL'], 2),
              round(rec['dlfin']['DL'], 2), flush=True)
