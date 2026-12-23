"""Paper rankings of the final CLASH table, in two versions:
  no_grid               : GRID/REPRO functions removed
  no_grid_no_nested_pow : also functions with a pow(...) nested inside a pow(...) removed
With --no-const, each version is also written with suffix _no_const: functions whose density has an additive
constant term removed (HSC paper rule 2). The test is symbolic: rho is expanded and its x-independent additive
part taken; any non-zero part (a free parameter such as a2, a combination such as a0*a2, or a fixed number such
as the 1 in (a0 + a1/x + x)/x = 1 + a0/x + a1/x**2) counts. A constant has no effect on Delta Sigma in exact
arithmetic, but the quadrature does not cancel it exactly, so a free constant multiplies a small R-dependent
residual and can be tuned to fit noise. Profiles that only tend to a constant as a limit (e.g. a0/|a1|**(1/(x+1)))
are not caught: they are not constant terms and do change Delta Sigma.
In each, REPEATS of a better-ranked function are removed:
  (a) reparametrisation: the two functions describe exactly the same family of curves (checked
      numerically: each reproduces the other to 1e-6 relative accuracy at random parameter values,
      on r = 0.05-5 Mpc), or
  (b) same fit: -logL equal to within 0.01 in every one of the 20 clusters (re-run functions only:
      per-cluster values exist only for functions re-run at N=5000).
Repeats are searched down to --depth (DL); below it every function is listed (no removal) and the
'checked' column is False. Literature profiles are given as Delta L(D) w.r.t. the best function (and
the rank they would have in each version, for reference).

  python paper_rankings.py [--depth 181] [--no-const]
Writes results_final/paper_tables/ranking_<version>.{csv,txt}, repeats_<version>.csv, table_<version>.tex
"""
import argparse
import math
import os
import signal
import sys
import warnings

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import global_local_final as G  # noqa: E402
import rerun_nll_from_files as RN  # noqa: E402
from build_combined_global_local import nested_pow  # noqa: E402

warnings.filterwarnings('ignore')
OUT = f'{HERE}/results_final/paper_tables'
PROFILES = [  # name, latex, comp, residual, parameter, function, DL  (values of the paper table)
    ('Isothermal', r'\theta_0/r^2', 5, 120.71, 28.76, 5.49, 154.96),
    ('NFW', r'\theta_0/[r(|\theta_1|+r)^2]', 9, 91.05, 56.24, 15.18, 162.47),
    ('Burkert', r'\theta_0/[r(\theta_1+r)(\theta_1+r^2)]', 13, 98.47, 60.10, 20.92, 179.50),
    ('pISO', r'\theta_0/(1+(r/\theta_1)^2)', 9, 109.60, 71.17, 15.18, 195.95),
    ('gNFW', r'\theta_0/[r(|\theta_1|+r)^{\theta_2}]', 9, 77.12, 114.49, 14.48, 206.10),
    ('DZ', r'\theta_0/[r^{\theta_1}(\theta_2+r^{1/2})^{2(3.5-\theta_1)}]', 17, 104.25, 88.33, 36.41, 228.99),
    ('Einasto', r'\theta_0\exp(\theta_1 r^{\theta_2})', 8, 77.44, 154.51, 12.88, 244.83),
    ('DC14', r'\theta_0/[r^{\theta_1}(\theta_2+r^{\theta_4})^{(\theta_3-\theta_1)/\theta_4}]', 17, 72.17, 142.80, 30.46, 245.43),
]

X = sp.Symbol('x')
A = sp.symbols('a0:5')
R = np.geomspace(0.05, 5, 60)
rng = np.random.default_rng(1)
_fn = {}


def has_const(f, timeout=20):
    """True if rho = c + g(x) with c independent of x and c != 0 (see module docstring); None if sympy times out."""
    def _alarm(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        e = sp.sympify(f, locals={'Abs': sp.Abs, 'pow': sp.Pow, 'x': X})
        return sp.expand(e).as_independent(X, as_Add=True)[0] != 0
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def mk(f):
    if f not in _fn:
        e = sp.sympify(f, locals={'Abs': sp.Abs, 'pow': sp.Pow})
        k = 1 + max([int(str(s)[1]) for s in e.free_symbols if str(s).startswith('a')], default=-1)
        _fn[f] = (sp.lambdify((X,) + A[:k], e, 'numpy'), k)
    return _fn[f]


def ev(fn, p):
    with np.errstate(all='ignore'):
        return np.asarray(fn(R, *p), float) * np.ones_like(R)


def samples(fn, k, n=4):
    out, tries = [], 0
    while len(out) < n and tries < 2000:
        tries += 1
        th = rng.choice([-1, 1], k) * 10 ** rng.uniform(-0.7, 0.7, k)
        y = ev(fn, th)
        if np.all(np.isfinite(y)) and (np.all(y > 0) or np.all(y < 0)) and np.abs(y).max() / np.abs(y).min() < 1e4:
            out.append(y)
    return out


def can_mimic(fn, k, y, starts=150):
    for _ in range(starts):
        p0 = rng.choice([-1, 1], k) * 10 ** rng.uniform(-1.5, 1.5, k)

        def res(p):
            r = (ev(fn, p) - y) / np.abs(y)
            return np.where(np.isfinite(r), r, 1e3)
        try:
            s = least_squares(res, p0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
        except Exception:
            continue
        if np.abs(s.fun).max() < 1e-6:
            return True
    return False


_eq = {}


def equivalent(f1, f2):
    key = (f1, f2) if f1 < f2 else (f2, f1)
    if key not in _eq:
        (a, ka), (b, kb) = mk(f1), mk(f2)
        if ka != kb or ka == 0:
            _eq[key] = f1.replace(' ', '') == f2.replace(' ', '')
        else:
            sa, sb = samples(a, ka), samples(b, kb)
            # quick reject: one curve, 30 starts each way (true reparametrisations pass this easily)
            if not (sa and sb and can_mimic(b, kb, sa[0], 30) and can_mimic(a, ka, sb[0], 30)):
                _eq[key] = False
            else:
                _eq[key] = all(can_mimic(b, kb, y) for y in sa) and all(can_mimic(a, ka, y) for y in sb)
    return _eq[key]


def per_cluster_vectors(t):
    """-logL in each cluster for the re-run rows of t (index -> 20-vector)."""
    cache, need, loc = {}, {}, {}
    for x in t[t.source != 'original'].itertuples():
        c = int(x.comp)
        key = (x.source, c)
        if key not in cache:
            cache[key] = G.first_row(f'{G.HERE}/verify_glamdring/{G.RUN_LIB[x.source]}/compl_{c}/all_equations_{c}.txt')
        hit = [(s, cache[key][s]) for s in (x.rerun_function, x.rerun_library_string) if isinstance(s, str) and s in cache[key]]
        if not hit:
            continue
        need.setdefault(key, set()).add(hit[0][1])
        loc[x.Index] = (key, hit[0][1])
    vec = {}
    for key, rows in need.items():
        for j, n in enumerate(G.NAMES):
            got = G.read_rows(f'{RN.outdir(key[0], n)}/codelen_matches_comp{key[1]}.dat', rows)
            for row in rows:
                vec.setdefault((key, row), np.zeros(len(G.NAMES)))[j] = got[row][0]
    return {i: vec[v] for i, v in loc.items()}


def dedup(t, V, depth):
    kept, rep = [], {}
    for i in t.index:
        x = t.loc[i]
        if x.DL_final > depth:
            break
        hit = None
        for j in kept:
            y = t.loc[j]
            if i in V and j in V:
                d = np.abs(V[i] - V[j]).max()
                if d < 0.01:
                    hit = (j, 'same -logL (0.01) in all 20 clusters')
                    break
                close = d < 0.5
            else:
                close = abs(x.negloglike - y.negloglike) < 1.0     # un-rerun: totals only
            if close and equivalent(x.function, y.function):
                hit = (j, 'reparametrisation')
                break
        if hit:
            rep[i] = hit
        else:
            kept.append(i)
        if (len(kept) + len(rep)) % 25 == 0:
            print(f'    {len(kept) + len(rep)} checked (DL {x.DL_final:.1f}), {len(rep)} repeats', flush=True)
    return rep


def write(name, t, rep, depth):
    best = t.DL_final.iloc[0]
    keep = t[~t.index.isin(rep)].copy()
    keep.insert(0, 'rank', range(1, len(keep) + 1))
    keep['delta_DL'] = keep.DL_final - best
    keep['repeats_checked'] = keep.DL_final <= depth
    keep['n_repeats_removed'] = [sum(1 for v in rep.values() if v[0] == i) for i in keep.index]
    cols = ['rank', 'function', 'comp', 'DL_final', 'delta_DL', 'negloglike', 'codelen', 'aifeyn', 'status',
            'source', 'nested_pow', 'repeats_checked', 'n_repeats_removed']
    if 'const_term' in keep:
        cols.insert(cols.index('nested_pow') + 1, 'const_term')
    keep[cols].to_csv(f'{OUT}/ranking_{name}.csv', index=False)
    rows = [[f'{r.rank:6d}', f'{r.DL_final:8.2f}', f'{r.delta_DL:7.2f}', f'{r.negloglike:8.2f}', f'{r.codelen:7.2f}',
             f'{r.aifeyn:6.2f}', f'{int(r.comp):3d}', f'{r.status:8s}', ('' if r.repeats_checked else '*'), r.function]
            for r in keep.itertuples()]
    with open(f'{OUT}/ranking_{name}.txt', 'w') as f:
        f.write(f'# CLASH final ranking, version {name}; repeats removed down to DL {depth} (* = below that depth, not checked)\n')
        f.write('#  rank       DL     dDL    -logL codelen aifeyn comp status     function\n')
        for r in rows:
            f.write(' '.join(r) + '\n')
    rr = pd.DataFrame([dict(function=t.loc[i].function, comp=t.loc[i].comp, DL=t.loc[i].DL_final,
                            repeat_of=t.loc[j].function, repeat_of_DL=t.loc[j].DL_final, reason=w)
                       for i, (j, w) in rep.items()])
    rr.to_csv(f'{OUT}/repeats_{name}.csv', index=False)
    prof = []
    for p in PROFILES:
        prof.append(dict(profile=p[0], DL=p[6], delta_DL=round(p[6] - best, 2),
                         rank_if_listed=int((keep.DL_final < p[6]).sum() + 1),
                         rank_is_upper_limit=bool(p[6] > depth)))
    pd.DataFrame(prof).to_csv(f'{OUT}/profiles_{name}.csv', index=False)
    return keep, rr, prof


def latex(f):
    s = f.replace(' ', '')
    e = sp.sympify(f, locals={'Abs': sp.Abs, 'pow': sp.Pow})
    out = sp.latex(e, symbol_names={X: 'r', **{a: rf'\theta_{{{i}}}' for i, a in enumerate(A)}})
    return out if s else f


def tex(name, keep, prof, n=10):
    L = [r'\begin{tabular}{c c c c c c c}', r'\hline',
         r'Rank & $\rho(r) / 10^{12} M_{\odot}\,\mathrm{Mpc}^{-3}$ & Complexity & \multicolumn{4}{c}{Description length} \\',
         r'\cline{4-7}', r'& & & Residual$^{1}$ & Parameter$^{2}$ & Function$^{3}$ & Total \\', r'\hline']
    for r in keep.head(n).itertuples():
        L.append(f'{r.rank} & ${latex(r.function)}$ & {int(r.comp)} & {r.negloglike:.2f} & {r.codelen:.2f} & '
                 f'{r.aifeyn:.2f} & {r.DL_final:.2f} \\\\')
    L += [r'\hline', r'$\Delta L(D)$ & Literature profile & & & & & \\', r'\hline']
    for p, q in zip(PROFILES, prof):
        L.append(f'+{q["delta_DL"]:.1f} & {p[0]}: ${p[1]}$ & {p[2]} & {p[3]:.2f} & {p[4]:.2f} & {p[5]:.2f} & {p[6]:.2f} \\\\')
    L += [r'\hline', r'\end{tabular}']
    open(f'{OUT}/table_{name}.tex', 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--depth', type=float, default=181.0)
    ap.add_argument('--no-const', action='store_true',
                    help='also write every version with functions with an additive constant term removed (_no_const)')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv', dtype={'rank_original': 'object'})
    d = d[d.rank_final.notna() & ~d.status.isin(['GRID', 'REPRO'])].sort_values('DL_final', kind='stable')
    d['nested_pow'] = d.function.map(nested_pow)
    d = d.reset_index(drop=True)
    print(f'{len(d)} functions without grid artefacts; per-cluster vectors ...', flush=True)
    V = per_cluster_vectors(d[d.DL_final <= a.depth])
    print(f'  {len(V)} re-run functions with per-cluster -logL', flush=True)
    versions = [('no_grid', d), ('no_grid_no_nested_pow', d[~d.nested_pow])]
    if a.no_const:
        d['const_term'] = d.function.map(has_const)
        unk = d.const_term.isna()
        print(f'{int((d.const_term == True).sum())} functions with an additive constant term; '  # noqa: E712
              f'{int(unk.sum())} undecided (sympy timeout, kept)', flush=True)
        nc = d.const_term != True  # noqa: E712
        versions = [(n, t.assign(const_term=d.const_term)) for n, t in versions]
        versions += [('no_grid_no_const', d[nc]), ('no_grid_no_nested_pow_no_const', d[~d.nested_pow & nc])]
    for name, t in versions:
        rep = dedup(t, V, a.depth)
        keep, rr, prof = write(name, t, rep, a.depth)
        tex(name, keep, prof)
        nchk = int((t.DL_final <= a.depth).sum())
        print(f'\n{name}: {len(t)} functions; down to DL {a.depth}: {nchk} checked, {len(rep)} repeats removed '
              f'({(rr.reason == "reparametrisation").sum() if len(rr) else 0} reparametrisations, '
              f'{(rr.reason != "reparametrisation").sum() if len(rr) else 0} same fits); {len(keep)} listed')
        print('  ' + '; '.join(f'{q["profile"]} +{q["delta_DL"]:.1f} (rank {"<=" if q["rank_is_upper_limit"] else ""}{q["rank_if_listed"]})' for q in prof))
        print(keep.head(12)[['rank', 'DL_final', 'comp', 'function']].to_string(index=False))
    print(f'-> {OUT}/')


if __name__ == '__main__':
    main()
