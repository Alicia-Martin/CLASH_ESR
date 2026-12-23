"""Independent check of flrsel / flrmin: adaptive quadrature for the shear, residual-based finite differences for the full Hessian.

    python verify_floor.py DETDIR 'FUNCTION' ['FUNCTION' ...]   (cwd = analysis/)
"""
import glob, json, math, os, sys, warnings
os.environ.update(OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.integrate import quad
from scipy.linalg import solve_triangular
import tier2_dl, esr_lite, bakeoff2 as B
np.seterr(all='ignore')
Q = dict(epsabs=0, epsrel=1e-9, limit=300)
REC = {r['fn']: r for d in sys.argv[1].split(',') for f in glob.glob(f'{d}/*.jsonl') for r in map(json.loads, open(f))}


def model(code, p, R, scr, fw):
    env = {'pow': np.power, 'Abs': np.abs, **{f'a{i}': np.float64(v) for i, v in enumerate(p)}}
    rho = lambda r: eval(code, env, {'x': np.float64(r)})  # noqa: E731
    out = []
    for r in R:
        i = quad(lambda t: rho(t) * t * t, 1e-6, r, **Q)[0] * 4 / r ** 2
        o = quad(lambda u: -2 * r * rho(r * np.cosh(u)) * np.cosh(u) * np.exp(-2 * u), 0, np.arccosh(1e4 / r), **Q)[0]
        s = 2 * r * quad(lambda u: rho(r * np.cosh(u)) * np.cosh(u), 0, np.arccosh(10 / r), **Q)[0]
        out.append((i + o) / (1 - fw * s / scr))
    return np.array(out)


def one(a):
    fn, n, lf, s = a
    c, code = REC[fn]['clusters'][n][s], compile(fn, 'fn', 'eval')
    R, y, L = (np.asarray(v) for v in esr_lite.load_likelihood(n))
    W = lambda v: solve_triangular(L, v, lower=True, check_finite=False)  # noqa: E731
    f = lambda p: W(model(code, p, R, *lf) - y)  # noqa: E731
    m, q = np.array(c['mle'], float), np.array(c['params'], float)
    v, on = 0.5 * np.sum(f(q) ** 2), np.flatnonzero(m)
    if not len(on):
        return fn, s, n, c['nll'], c['codelen'], v, 0.0, np.nan
    k, r0 = len(m), f(m)
    h = np.zeros(k)
    for j in on:   # step: 0.05 σ_j, at most 1e-3 |θ_j|
        e = 1e-4 * abs(m[j]) * (np.arange(k) == j)
        h[j] = min(1e-3 * abs(m[j]), 0.05 / max(np.linalg.norm((f(m + e) - f(m - e)) / (2 * e[j])), 1e-300))
    E = np.diag(h)
    P = {(i, t): f(m + t * E[i]) for i in on for t in (-1, 1)}
    J = {i: (P[i, 1] - P[i, -1]) / (2 * h[i]) for i in on}
    H = np.zeros((k, k))
    for i in on:
        H[i, i] = J[i] @ J[i] + r0 @ (P[i, 1] - 2 * r0 + P[i, -1]) / h[i] ** 2
        for j in on[on > i]:
            d = (f(m + E[i] + E[j]) - f(m + E[i] - E[j]) - f(m - E[i] + E[j]) + f(m - E[i] - E[j])) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = J[i] @ J[j] + r0 @ d
    z = np.flatnonzero(q)
    S = H[np.ix_(z, z)] * np.outer(np.abs(q[z]), np.abs(q[z])) / 12
    w = np.linalg.eigvalsh(S) if len(z) else np.array([])
    return fn, s, n, c['nll'], c['codelen'], v, float(np.sum(math.log(2) + 0.5 * np.log(np.maximum(w, 1)))), w[0] if len(w) else np.nan


if __name__ == '__main__':
    names = list(next(iter(REC.values()))['clusters'])
    T = [(fn, n, lf, s) for fn in sys.argv[2:] for s in ('flrsel', 'flrmin') for n, lf in zip(names, B.lensing_factors(names))]
    with ProcessPoolExecutor(10) as ex:
        O = list(ex.map(one, T))
    for fn in sys.argv[2:]:
        for s in ('flrsel', 'flrmin'):
            o = [x for x in O if x[:2] == (fn, s)]
            A = REC[fn]['aifeyn']
            d = [(n, round(v - a, 3), round(cl - b, 3)) for _, _, n, a, b, v, cl, _ in o if abs(v - a) > 0.02 or abs(cl - b) > 0.02]
            print(f"{fn:36s} {s}: recorded {sum(x[3] + x[4] for x in o) + A:7.2f}  checked {sum(x[5] + x[6] for x in o) + A:7.2f}  "
                  f"(nll {sum(x[3] for x in o):.2f} / {sum(x[5] for x in o):.2f}, code {sum(x[4] for x in o):.2f} / {sum(x[6] for x in o):.2f})  differing clusters {d}")
