"""Copy tier-2 records without constant-density functions: python no_const.py OUT.jsonl DIR [DIR ...]

Dropped: densities with an additive constant term (paper_rankings.has_const), and densities that tend to a non-zero constant at large r
for most parameter values (levels), e.g. (x + 1/x)/(a0 + a1*x). ΔΣ is blind to a constant.
"""
import ast, glob, json, os, signal, sys  # signal: used by has_const
import numpy as np
import sympy as sp

np.seterr(all='ignore')
X = sp.Symbol('x')
exec(ast.unparse([n for n in ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper_rankings.py')).read()).body if getattr(n, 'name', '') == 'has_const'][0]))


def levels(f, n=400):
    """fraction of random parameter values (|a| in 0.01-100) for which the density tends to a non-zero constant"""
    rng = np.random.default_rng(0)
    a = 10 ** rng.uniform(-2, 2, (4, n)) * rng.choice([-1, 1], (4, n))
    env = {'pow': np.power, 'Abs': np.abs, **{f'a{i}': a[i] for i in range(4)}}
    v = [np.broadcast_to(eval(f, {**env, 'x': np.float64(x)}), (n,)) for x in (1e7, 1e9, 1e11)]
    return np.mean(np.isfinite(v[2]) & (np.abs(v[2]) > 0) & (np.abs(v[2] / v[0] - 1) < 1e-3) & (np.abs(v[2] / v[1] - 1) < 1e-4))


def constant(f):
    return bool(has_const(f)) or levels(f) > 0.5


if __name__ == '__main__':
    keep, n = [], 0
    for d in sys.argv[2:]:
        for g in sorted(glob.glob(f'{d}/*.jsonl')):
            for l in open(g):
                n += 1
                if not constant(json.loads(l)['fn']):
                    keep.append(l)
    open(sys.argv[1], 'w').writelines(keep)
    print(n, 'forms,', len(keep), 'kept')
