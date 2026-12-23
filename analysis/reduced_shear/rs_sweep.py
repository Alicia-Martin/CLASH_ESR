"""CLASH sweep of an ESR library with a characteristic density and radius: ρ(r) = ρ_s f(r/r_s), ρ_s > 0, r_s > 0 (Mpc).

ρ_s (r_s) is added only if f does not already have a free amplitude (radius scale): with it the family, hence the best fit, is
unchanged and the extra parameter would be exactly degenerate (as analysis/add_rho_rs_best100.py). The test is the rank
of the Jacobian of f in (a, ln ρ_s, ln r_s) at random points; ρ_s is tried first, then r_s ('extra' in the output).
Per function, one compiled objective for all clusters (bins padded):
  draws   --draws random (a, r_s), the amplitude by linear least squares on ΔΣ where ρ_s is free; best --nstart distinct -> BFGS
  prev    the best fit of the sweep without ρ_s, r_s (--prev) at ρ_s = r_s = 1, so nll <= that fit's
  pin     each a_i = 0 from the best, BFGS;  cross: BFGS from every other cluster's best
  score   3 best distinct candidates at N = 5000; Hessian there in (a, ln ρ_s, ln r_s)
Objective: tier2_dl.make_nll's (reduced shear, Σ truncated at --rmax, poles and negative densities rejected).
Code lengths, both with every parameter costing at least log 2 and no snapping, from S_ij = θ_i θ_j ∂²nll/∂θ_i∂θ_j (saved):
  codelen (diagonal rule)  Σ_i [log 2 + max(0, ½ log S_ii/12)]
  codelen_full             Σ_m [log 2 + max(0, ½ log λ_m/12)], λ_m the eigenvalues of S
aifeyn is that of f alone. One json line per function; restartable. Run with cwd = analysis/.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
import argparse, fcntl, json, math, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import esr_lite, esd_fixed
import bakeoff2 as B
import tier2_dl as D
from det_score import hessian

jax.config.update('jax_enable_x64', True)
N_S, N_F, BAD = 1000, 5000, B.BAD


def load():
    names = open(f'{B.DATA}/cluster_names.txt').read().split()
    liks, lfs = [esr_lite.load_likelihood(n) for n in names], B.lensing_factors(names)
    m = max(len(l[0]) for l in liks)
    X, Y, L, W = np.zeros((len(names), m)), np.zeros((len(names), m)), np.tile(np.eye(m), (len(names), 1, 1)), np.zeros((len(names), m))
    for i, (x, y, l) in enumerate(liks):
        n = len(x)
        X[i], Y[i, :n], L[i, :n, :n], W[i, :n] = np.pad(np.asarray(x), (0, m - n), mode='edge'), y, l, 1
    return names, [jnp.asarray(v) for v in (X, Y, L, W, np.array([s for s, _ in lfs]), np.array([f for _, f in lfs]))]


def extras(eq, k):
    """(amplitude missing, scale missing)"""
    rng, x, votes = np.random.default_rng(0), np.linspace(0.2, 3.0, 60), []
    F = lambda q: jnp.broadcast_to(jnp.exp(q[k]) * eq(jnp.asarray(x) * jnp.exp(-q[k + 1]), *[q[i] for i in range(k)]), x.shape)  # noqa: E731
    F, J = jax.jit(F), jax.jit(jax.jacfwd(F))
    for _ in range(400):
        q = np.append(rng.uniform(0.3, 2.5, k) * rng.choice([-1, 1], k), [0.0, 0.0])
        f, j = np.asarray(F(q)), np.asarray(J(q))
        a = np.abs(f)
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(j))) or a.max() == 0 or a.max() > 1e8 * a.min():
            continue
        nrm = np.linalg.norm(j, axis=0)
        j = np.where(nrm > 1e-10 * nrm.max(), j / np.where(nrm > 0, nrm, 1.0), 0.0)   # a zero column is never independent
        indep = lambda A, b: np.linalg.norm(b - A @ np.linalg.lstsq(A, b, rcond=1e-12)[0]) > 1e-7 if A.shape[1] else np.any(b != 0)  # noqa: E731
        amp = indep(j[:, :k], j[:, k])
        votes.append((amp, indep(j[:, :k + amp], j[:, k + 1])))
        if len(votes) == 6:
            break
    if not votes:   # no regular point in the test range: keep both
        return True, True
    return tuple(bool(v) for v in np.mean(votes, axis=0) > 0.5)


class Fn:
    def __init__(self, fn, data, rmax):
        self.eq, self.k = esr_lite.get_eq_numpy(fn)
        eq, k = self.eq, self.k
        self.amp, self.scale = extras(eq, k)
        self.n = n = k + self.amp + self.scale
        self.data = data
        X, Y, L, W, SC, FW = data
        ia, ir = k, k + self.amp

        def rho_of(q):
            la, lr = q[ia] if self.amp else 0.0, q[ir] if self.scale else 0.0
            return lambda r, *_: jnp.exp(la) * eq(r * jnp.exp(-lr), *[q[i] for i in range(k)])

        def nll(q, c, N):
            rho = rho_of(q)
            eds = esd_fixed.ExcessSurfaceDensity.calculate(X[c], rho, params=(), num_points=N)
            sig = esd_fixed.surface_density(X[c], rho, params=(), num_points=N, r_max=rmax)
            kap = FW[c] * sig / SC[c]
            pred = jnp.where(kap < 1, eds / (1 - kap), jnp.inf)
            r = solve_triangular(L[c], jnp.where(W[c] > 0, pred - Y[c], 0.0), lower=True)
            return jnp.where(D.pole_free(rho, ()) & jnp.all(jnp.isfinite(q)), 0.5 * jnp.sum(r ** 2), jnp.inf)

        def amplitude(q, c):
            """q with the amplitude set by linear least squares on ΔΣ (0.7 of it, away from the κ = 1 wall)"""
            g = esd_fixed.ExcessSurfaceDensity.calculate(X[c], rho_of(q.at[ia].set(0.0)), params=(), num_points=300)
            g, y = (solve_triangular(L[c], jnp.where(W[c] > 0, v, 0.0), lower=True) for v in (g, Y[c]))
            s = jnp.dot(g, y) / jnp.dot(g, g)
            return q.at[ia].set(jnp.where(s > 0, jnp.log(jnp.where(s > 0, 0.7 * s, 1.0)), jnp.nan))

        start = (lambda q, c: amplitude(q, c)) if self.amp else (lambda q, c: q)
        self.f = {N: jax.jit(lambda q, c, N=N: nll(q, c, N)) for N in (N_S, N_F)}
        self.vg = jax.jit(jax.value_and_grad(lambda q, c: nll(q, c, N_S)))
        self.h = jax.jit(jax.hessian(lambda q, c: nll(q, c, N_F)))
        self.fb = jax.jit(jax.vmap(lambda q, c: nll(q, c, N_F), (0, None)))

        def batch(Q, c):
            Q = jax.lax.map(lambda q: start(q, c), Q, batch_size=16)
            return Q, jax.lax.map(lambda q: nll(q, c, 300), Q, batch_size=16)
        self.batch = jax.jit(batch)
        self.nev = 0

    def val(self, q, c, N=N_S):
        v = float(self.f[N](jnp.asarray(q, float), c))
        return v if np.isfinite(v) else BAD

    def fg(self, q, c):
        self.nev += 1
        v, g = self.vg(jnp.asarray(q, float), c)
        v = float(v)
        if not np.isfinite(v):
            return BAD, np.zeros(len(q))
        return v, np.nan_to_num(np.asarray(g, float), nan=0.0, posinf=0.0, neginf=0.0)

    def bfgs(self, q, c, free=None):
        q = np.asarray(q, float)
        free = np.arange(self.n) if free is None else free

        def fg(z):
            x = q.copy()
            x[free] = z
            v, g = self.fg(x, c)
            return v, g[free]
        x = q.copy()
        x[free] = B.bfgs(fg, q[free])
        v0, v1 = self.val(q, c), self.val(x, c)
        return (v1, x) if v1 <= v0 else (v0, q)


def distinct(cs, n, tol):
    out = []
    for v, q in sorted((c for c in cs if c[0] < BAD / 10), key=lambda c: c[0]):
        if all(np.max(np.abs(q - p) / (np.abs(p) + 1e-8)) > tol for _, p in out):
            out.append((v, q))
            if len(out) == n:
                break
    return out


def lengths(H, q, k):
    """S, diagonal-rule and full-Hessian code lengths; H in (a, ln ρ_s, ln r_s), exact zeros cost nothing"""
    t = np.append(np.abs(q[:k]), np.ones(len(q) - k))
    S = 0.5 * (H + H.T) * np.outer(t, t)
    on = t > 0
    if not on.any():
        return S, 0.0, 0.0
    A = S[np.ix_(on, on)]
    if not np.all(np.isfinite(A)):
        return S, np.inf, np.inf
    c = lambda w: float(np.sum(math.log(2) + 0.5 * np.log(np.maximum(w / 12, 1.0))))  # noqa: E731
    return S, c(np.diag(A)), c(np.linalg.eigvalsh(A))


def sweep(fn, data, a, seed, prev=None):
    F, ncl = Fn(fn, data, a.rmax), len(data[0])
    k, n, rng = F.k, F.n, np.random.default_rng(seed)
    rec = {'k': k, 'extra': ('ρ' if F.amp else '') + ('r' if F.scale else '')}
    if n == 0:
        v = [F.val(np.zeros(0), c, N_F) for c in range(ncl)]
        return {**rec, 'nll_c': v, 'codelen_c': [0.0] * ncl, 'codelen_full_c': [0.0] * ncl, 'params': [[]] * ncl, 'S': [[]] * ncl, 'nfev': 0}
    m, cands = a.draws, []
    w = np.where(np.arange(m)[:, None] % 2 == 0, 1.0, 4.0 if k else 1.0)   # half the shape draws within 10^±1, half 10^±4
    Q = np.zeros((m, n))
    Q[:, :k] = 10 ** (w * rng.uniform(-1, 1, (m, k))) * rng.choice([-1, 1], (m, k))
    if F.scale:
        Q[:, -1] = np.log(10) * rng.uniform(-3, 1.5, m)
    for c in range(ncl):
        q0, v0 = (np.asarray(z) for z in F.batch(jnp.asarray(Q), c))
        cs = [F.bfgs(q, c) for _, q in distinct([(v if np.isfinite(v) else BAD, q) for v, q in zip(v0, q0)], a.nstart, 0.3)]
        if prev is not None and prev[c] is not None:
            cs.append(F.bfgs(np.append(np.asarray(prev[c][:k], float), np.zeros(n - k)), c))
        cs = cs or [(BAD, Q[0])]
        b = min(cs, key=lambda t: t[0])[1]
        for i in range(k):
            z = b.copy()
            z[i] = 0.0
            cs.append(F.bfgs(z, c, np.flatnonzero(np.arange(n) != i)))
        cands.append(cs)
    bests = [min(cs, key=lambda t: t[0]) for cs in cands]
    for c in range(ncl):
        cands[c] += [F.bfgs(q, c) for j, (v, q) in enumerate(bests) if j != c and v < BAD / 10]
    out = {s: [] for s in ('nll_c', 'codelen_c', 'codelen_full_c', 'params', 'S')}
    for c in range(ncl):
        v, q = min(((F.val(p, c, N_F), p) for _, p in distinct(cands[c], 3, 1e-3)), key=lambda t: t[0], default=(BAD, None))
        ok = v < BAD / 10
        S, cd, cf = (None, np.inf, np.inf)
        if ok:
            H, _ = hessian(lambda p: F.h(p, c), lambda P: F.fb(P, c), q)
            S, cd, cf = lengths(H, q, k)
        for s, z in zip(out, (v if ok else np.inf, cd, cf, q.tolist() if ok else None, S.tolist() if ok else None)):
            out[s].append(z)
    return {**rec, **out, 'nfev': F.nev}


def library(d, comp):
    fns = open(f'{d}/unique_equations_{comp}.txt').read().splitlines()
    return fns, np.loadtxt(f'{d}/aifeyn_unique_{comp}.txt')


def run(comp, idx, fn, aif, data, a, prev):
    t0 = time.time()
    try:
        r = sweep(fn, data, a, [comp, idx], prev)
        s = {q: float(np.sum(r[q + '_c'])) for q in ('nll', 'codelen', 'codelen_full')}
    except Exception as e:
        r, s = {'error': repr(e)[:300]}, dict.fromkeys(('nll', 'codelen', 'codelen_full'), np.inf)
    return {'comp': comp, 'idx': idx, 'fn': fn, 'aifeyn': float(aif), **s, 'DL': s['nll'] + s['codelen'] + float(aif),
            'DL_full': s['nll'] + s['codelen_full'] + float(aif), **r, 'draws': a.draws, 'nstart': a.nstart, 'seconds': time.time() - t0}


def shared(tasks, counter):
    while True:
        with open(counter, 'a+') as f:
            fcntl.lockf(f, fcntl.LOCK_EX)
            f.seek(0)
            n = int(f.read() or 0)
            f.seek(0)
            f.truncate()
            f.write(str(n + 1))
        if n >= len(tasks):
            return
        yield tasks[n]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fn', nargs='*', help='functions given directly (tests)')
    ap.add_argument('--lib')
    ap.add_argument('--tasks', help='file of "comp idx" lines')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int, default=None)
    ap.add_argument('--prev', default=None, help="earlier sweep's best params, one 'c{comp}.jsonl' per complexity")
    ap.add_argument('--draws', type=int, default=256)
    ap.add_argument('--nstart', type=int, default=6)
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--counter', default=None, help='file shared by all workers: each takes the next task line from it (locked)')
    ap.add_argument('--out')
    a = ap.parse_args()
    names, data = load()
    if a.fn:
        for i, fn in enumerate(a.fn):
            r = run(0, i, fn, 0.0, data, a, None)
            print(f"{fn:34s} extra {r.get('extra')} nll {r['nll']:.2f} diag {r['codelen']:.2f} full {r['codelen_full']:.2f} "
                  f"nfev {r.get('nfev')} {r['seconds']:.0f} s {r.get('error', '')}", flush=True)
        sys.exit()
    tasks = [tuple(map(int, l.split())) for l in open(a.tasks) if l.strip()][a.start:a.stop]
    done = {(r['comp'], r['idx']) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    libs, prev = {}, {}
    for comp in sorted({c for c, _ in tasks}):
        libs[comp] = library(f'{a.lib}/compl_{comp}', comp)
        want = {i for c, i in tasks if c == comp}
        if a.prev:
            for l in open(a.prev.format(comp=comp)):
                i = int(l[:l.index(' ')])
                if i in want:
                    prev[comp, i] = l[l.index(' '):]
    for comp, i in (shared(tasks, a.counter) if a.counter else tasks):
        if (comp, i) in done or not np.isfinite(libs[comp][1][i]):
            continue
        p = prev.get((comp, i))
        rec = run(comp, i, libs[comp][0][i], libs[comp][1][i], data, a, json.loads(p) if p else None)
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        jax.clear_caches()
