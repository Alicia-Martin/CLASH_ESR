#!/usr/bin/env python3
"""Give every best-100 CLASH function a free amplitude (rho_0) and a free radius scale (r_s), adding new
parameters ONLY where the function does not already have them.

Why only where missing: if f already has a free scale, rho_0 f(x/r_s) is the same family as f (r_s is
absorbed by the existing parameters), so a literal extra r_s would be exactly degenerate (singular Fisher
matrix, double-counted codelen). Same for the amplitude. After this step every function has both, and
each pays only for what it lacked.

Tests (numerical, on x in [0.2, 3], at 6 random parameter points |a| in 0.3..2.5 with random signs,
J = df/da by central differences, residual relative to the norm of the target):
  free scale      x df/dx in span(J)      (as CLASH_SPARC/check_radius_scale.py)
  free amplitude  f in span(J)
  no degeneracy   J has full column rank (smallest/largest singular value of the column-normalised J > 1e-7)
For a function missing k of the two, every way of inserting k new parameters into its ESR tree is tried,
each as a multiplicative ('*' a_new subtree) or additive ('+' a_new subtree) insertion at any node, and in
every generated tree (variant) of the function in the library. A candidate is accepted if it passes all three
tests; it contains the original family (a_new = 1 resp. 0), has a free scale and amplitude and the right
dimension, so it is (locally) the same family as rho_0 f(x/r_s). The shortest accepted tree is kept
(ties: lower aifeyn, then root amplitude, then first found). If none passes, the literal
a_n * f(x/a_{n+1}) is used and flagged.

ESR conventions (from the library files): operators x, a_i, inv, +, -, *, /, pow (pow(Abs(A),B)), x**2 as
'*' x x; complexity = len(tree); aifeyn = len(tree) ln(n_distinct_operators + has_param) + sum ln|ints|
(esr.generation.generator.aifeyn_complexity; reproduces the library aifeyn values).

Inputs:  results_final/best100_hsc_sparc_library (selection.csv + compl_N files)
         results_final/best100_hsc_sparc_radius_scale.tsv (cross-check of the scale test)
Outputs: results_final/best100_rho_rs/added_params.csv   one row per best-100 function: what was added, new form
         results_final/best100_rho_rs/library/compl_N/    ESR library of the MODIFIED functions only
                                                          (unique_equations, all_equations, matches, aifeyn, trees,
                                                          inv_subs, logconst; one variant per function)
Unchanged functions (already had both) keep their existing CLASH/HSC/SPARC results.
"""
import csv
import itertools
import math
import os
import re
import warnings

import numpy as np
import sympy as sp

warnings.filterwarnings('ignore')
np.seterr(all='ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, 'results_final', 'best100_hsc_sparc_library')
OUT = os.path.join(HERE, 'results_final', 'best100_rho_rs')
SCALE_TSV = os.path.join(HERE, 'results_final', 'best100_hsc_sparc_radius_scale.tsv')
MAX_PARAMS = 4                 # ESR files hold a0..a3
TOL, RANK_TOL = 1e-8, 1e-7
XS = np.linspace(0.2, 3.0, 60)
BINARY, UNARY = {'+', '-', '*', '/', 'pow'}, {'inv'}
NS = {'pow': np.power, 'Abs': np.abs}


# ---------------------------------------------------------------- trees
def parse_tree(line):
    return [t for t in line.strip().strip('[]').replace("'", ' ').replace(',', ' ').split()]


def span(tree, i):
    """index just past the subtree starting at i"""
    need = 1
    while need:
        t = tree[i]
        need += (2 if t in BINARY else 1 if t in UNARY else 0) - 1
        i += 1
    return i


def to_str(tree):
    def rec(i):
        t = tree[i]
        if t in BINARY:
            a, j = rec(i + 1)
            b, k = rec(j)
            if t == 'pow':
                return f'pow(Abs({a}),{b})', k
            return f'({a} {t} {b})', k
        if t == 'inv':
            a, j = rec(i + 1)
            return f'(1/{a})', j
        return t, i + 1
    s, end = rec(0)
    assert end == len(tree), tree
    return s


def aifeyn(tree):
    params = {t for t in tree if re.fullmatch(r'a\d', t)}
    ints = [abs(int(t)) or 1 for t in tree if t.lstrip('-').isdigit()]
    ops = [t for t in tree if t not in params and not t.lstrip('-').isdigit()]
    nop = len(set(ops)) + int(len(ops) != len(tree))
    return len(tree) * math.log(nop) + sum(math.log(n) for n in ints)


def nparams(s):
    return len(set(re.findall(r'\ba(\d)\b', s)))


# ---------------------------------------------------------------- numerical tests
def evaluate(s, x, p):
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        d = dict(NS, x=x, **{f'a{i}': p[i] for i in range(len(p))})
        return np.broadcast_to(np.asarray(eval(s, d), dtype=float), x.shape)


_SX = sp.Symbol('x', positive=True)
_SA = sp.symbols('a0:6', real=True)
_LOC = {**{f'a{i}': _SA[i] for i in range(6)}, 'x': _SX, 'pow': sp.Pow, 'Abs': sp.Abs}
_CACHE = {}


def _derivs(s):
    """lambdified f, x df/dx and df/da_i (exact, SymPy), cached"""
    if s not in _CACHE:
        f = sp.sympify(s, locals=_LOC)
        ps = sorted((q for q in f.free_symbols if q != _SX), key=str)
        lam = lambda e: sp.lambdify([_SX] + ps, e, 'numpy')
        _CACHE[s] = (len(ps), lam(f), lam(_SX * sp.diff(f, _SX)), [lam(sp.diff(f, q)) for q in ps])
    return _CACHE[s]


def properties(s, rng, npoints=6):
    """(scale_res, amp_res, min_singular) maxima/minimum over random points; None if never finite.
    Exact derivatives; a parameter point is skipped if f is not finite or varies by > 1e8 on the grid
    (a pole inside [0.2, 3])."""
    n, F, G, Js = _derivs(s)
    sres, ares, sv = [], [], []
    tries = 0
    while len(sres) < npoints and tries < 80:
        tries += 1
        p = rng.uniform(0.3, 2.5, n) * rng.choice([-1, 1], n)
        bc = lambda v: np.broadcast_to(np.asarray(v, dtype=float), XS.shape)
        try:
            f, g = bc(F(XS, *p)), bc(G(XS, *p))
            J = np.column_stack([bc(j(XS, *p)) for j in Js]) if Js else np.zeros((len(XS), 0))
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g)) and np.all(np.isfinite(J))):
            continue
        af = np.abs(f)
        if af.max() == 0 or af.max() > 1e8 * max(af.min(), 1e-300) or np.linalg.norm(g) == 0 \
                or np.any(np.linalg.norm(J, axis=0) == 0):
            continue
        Jn = J / np.linalg.norm(J, axis=0)
        c = np.linalg.lstsq(Jn, g, rcond=None)[0]
        sres.append(np.linalg.norm(g - Jn @ c) / np.linalg.norm(g))
        c = np.linalg.lstsq(Jn, f, rcond=None)[0]
        ares.append(np.linalg.norm(f - Jn @ c) / np.linalg.norm(f))
        s_ = np.linalg.svd(Jn, compute_uv=False)
        sv.append(s_[-1] / s_[0])
    if len(sres) < 3:
        return None
    return max(sres), max(ares), min(sv)


def ok(props, need_scale=True, need_amp=True):
    if props is None:
        return False
    s, a, r = props
    return (s < TOL or not need_scale) and (a < TOL or not need_amp) and r > RANK_TOL


# ---------------------------------------------------------------- candidates
def is_const(sub):
    """parameter-free subtree that is constant in x (e.g. x/x = 1, or an integer)"""
    if any(re.fullmatch(r'a\d', t) for t in sub):
        return False
    v = evaluate(to_str(sub), XS, [])
    return bool(np.all(np.isfinite(v)) and np.ptp(v) == 0)


def moves(tree, i, pnew):
    """trees with pnew put at site i: '*' or '+' insertion, or replacing a constant subtree"""
    j = span(tree, i)
    out = [tree[:i] + [op, pnew] + tree[i:j] + tree[j:] for op in '*+']
    if is_const(tree[i:j]):
        out.append(tree[:i] + [pnew] + tree[j:])
    return out


def insertions(tree, newp):
    """all trees with the new parameters put in (one per site; two sites, or both at one site, for two)"""
    sites = range(len(tree))
    if len(newp) == 1:
        return [t for i in sites for t in moves(tree, i, newp[0])]
    out = []
    for i, k in itertools.combinations(sites, 2):     # k > i: apply at k first so i stays valid
        for pa, pb in (newp, newp[::-1]):
            for t1 in moves(tree, k, pb):
                out += moves(t1, i, pa)
    for i in sites:                                   # both at the same site
        j = span(tree, i)
        for o1, o2 in itertools.product('*+', repeat=2):
            out.append(tree[:i] + [o1, newp[0], o2, newp[1]] + tree[i:j] + tree[j:])
    return out


def subset_substitutions(tree, newp, need_amp, need_scale):
    """x -> x/r_s at every non-empty subset of the x's (r_s = last new param), times a root amplitude if needed
    (and, when an amplitude is needed, also with the amplitude inserted anywhere instead of at the root)"""
    if not need_scale:
        return []
    xi = [i for i, t in enumerate(tree) if t == 'x']
    out = []
    for k in range(1, len(xi) + 1):
        for sub in itertools.combinations(xi, k):
            t = []
            for i, tok in enumerate(tree):
                t += ['/', 'x', newp[-1]] if i in sub else [tok]
            if need_amp:
                out += [t1 for i in range(len(t)) for t1 in moves(t, i, newp[0])]
            else:
                out.append(t)
    return out


def literal(tree, newp, need_amp, need_scale):
    t = []
    for tok in tree:
        t += (['/', 'x', newp[-1]] if (tok == 'x' and need_scale) else [tok])
    if need_amp:
        t = ['*', newp[0]] + t
    return t


def main():
    rng = np.random.default_rng(1)
    os.makedirs(OUT, exist_ok=True)
    sel = list(csv.DictReader(open(os.path.join(LIB, 'selection.csv'))))
    sel = [r for r in sel if int(r['rank']) <= 100]
    scale_ref = {int(r['rank']): r['has_scale'] == 'YES'
                 for r in csv.DictReader(open(SCALE_TSV), delimiter='\t')}
    rows, newlib = [], {}
    for r in sel:
        rank, comp, s = int(r['rank']), int(r['comp']), r['library_string']
        d = os.path.join(LIB, f'compl_{comp}')
        uniq = open(f'{d}/unique_equations_{comp}.txt').read().splitlines()
        A = open(f'{d}/all_equations_{comp}.txt').read().splitlines()
        T = open(f'{d}/trees_{comp}.txt').read().splitlines()
        M = [int(float(v)) for v in open(f'{d}/matches_{comp}.txt').read().split()]
        ui = uniq.index(s)
        trees = [parse_tree(T[k]) for k in range(len(A)) if M[k] == ui]
        trees = [t for t in trees if len(t) == comp and all(re.fullmatch(r'a\d|x|-?\d+|inv|pow|[-+*/]', u) for u in t)]
        trees = list({tuple(t): t for t in trees}.values())
        n = nparams(s)
        props = properties(s, rng)
        has_scale = props is not None and props[0] < TOL
        has_amp = props is not None and props[1] < TOL
        if has_scale != scale_ref.get(rank, has_scale):
            print(f'  WARNING rank {rank}: scale test {has_scale} vs tsv {scale_ref[rank]}')
        need = [k for k, h in (('amp', has_amp), ('scale', has_scale)) if not h]
        row = dict(rank=rank, comp=comp, function=r['function'], library_string=s, nparam=n,
                   has_amplitude='YES' if has_amp else 'no', has_scale='YES' if has_scale else 'no',
                   added='+'.join(need) if need else '-', new_function='', new_comp='', new_nparam='',
                   new_aifeyn='', how='', new_tree='')
        if need:
            newp = [f'a{n + i}' for i in range(len(need))]
            best = None
            cands = {}
            for t0 in trees:
                for t in insertions(t0, newp) + subset_substitutions(t0, newp, 'amp' in need, 'scale' in need):
                    cands.setdefault(tuple(t), (len(t), aifeyn(t), 0 if t[:2] == ['*', newp[0]] else 1))
            for t, key in sorted(cands.items(), key=lambda kv: kv[1]):    # shortest first: first pass wins
                try:
                    if ok(properties(to_str(list(t)), rng)):
                        best = (key, list(t))
                        break
                except Exception:
                    continue
            if best is None:
                t = literal(trees[0], newp, 'amp' in need, 'scale' in need)
                how = 'literal rho0*f(x/rs)' + ('' if ok(properties(to_str(t), rng)) else ' (FAILS tests)')
            else:
                t, how = best[1], 'minimal insertion'
            fs = to_str(t)
            row.update(new_function=fs, new_comp=len(t), new_nparam=nparams(fs), new_aifeyn=f'{aifeyn(t):.6f}',
                       how=how + (' TOO MANY PARAMS' if nparams(fs) > MAX_PARAMS else ''),
                       new_tree=' '.join(t))
            lit = literal(trees[0], newp, 'amp' in need, 'scale' in need)
            newlib.setdefault(len(t), []).append((fs, t, lit))
        rows.append(row)
        print(f"#{rank:3d} c{comp} n{n} amp={row['has_amplitude']:3s} scale={row['has_scale']:3s} "
              f"add={row['added']:9s} {s}" + (f"  ->  [c{row['new_comp']}] {row['new_function']}  ({row['how']})" if need else ''),
              flush=True)

    with open(os.path.join(OUT, 'added_params.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ESR library of the modified functions (one variant each)
    libdir = os.path.join(OUT, 'library')
    # ESR's test_all_Fisher/match read per-comp files with np.loadtxt, which fails on a single row:
    # a comp with one function gets that function's literal rho0*f(x/rs) spelling as a padding row
    # (same family, so it should reach the same -logL: a check of the minimal form). Drop it from rankings.
    pads = []
    for comp, fl in list(newlib.items()):
        if len(fl) == 1:
            fs, t, lit = fl[0]
            ps = to_str(lit) if to_str(lit) != fs else f'x*(1/x)*{fs}'
            fl.append((ps, t, lit))          # same tree/aifeyn as the function, so the same DL is expected
            pads.append(dict(comp=comp, padding_function=ps, padding_for=fs, comp_of_function=comp))
    with open(os.path.join(OUT, 'padding.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['comp', 'padding_function', 'padding_for', 'comp_of_function'])
        w.writeheader()
        w.writerows(pads)
    for comp, fl in sorted(newlib.items()):
        fl = [(fs, t) for fs, t, _ in fl]
        d = os.path.join(libdir, f'compl_{comp}')
        os.makedirs(d, exist_ok=True)
        uniq = list(dict.fromkeys(fs for fs, _ in fl))
        def w(name, lines):
            open(f'{d}/{name}_{comp}.txt', 'w').write('\n'.join(lines) + '\n')
        w('unique_equations', uniq)
        w('all_equations', [fs for fs, _ in fl])
        w('matches', [f'{float(uniq.index(fs)):.18e}' for fs, _ in fl])
        w('aifeyn', [repr(aifeyn(t)) for _, t in fl])
        w('trees', ['[' + ' '.join(f"'{u}'" for u in t) + ']' for _, t in fl])
        w('inv_subs', ['' for _ in fl])
        w('logconst', [f'{0.0:.18e}' for _ in fl])
    nmod = sum(r['added'] != '-' for r in rows)
    print(f'\n{nmod}/{len(rows)} functions modified; '
          f"amp only {sum(r['added']=='amp' for r in rows)}, scale only {sum(r['added']=='scale' for r in rows)}, "
          f"both {sum(r['added']=='amp+scale' for r in rows)}")
    print('new library comps:', {c: len(v) for c, v in sorted(newlib.items())}, f'({len(pads)} padding rows, padding.csv)')
    print(f'-> {OUT}/added_params.csv, {libdir}/')


if __name__ == '__main__':
    main()
