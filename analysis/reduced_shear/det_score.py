"""Score fits with the parameter code length of ESR v0.2.1 (use_det_I=True, snap_choice=1; DeaglanBartlett/ESR e2337cb).

The rule, from esr/fitting/test_all_fisher.py (convert_params), per cluster, at the maximum-likelihood θ of the full model:
  codelen = -(k/2) log 3 + ½ log det H + Σ max(log|θ_i|, log Δ_i),  Δ_i = √(12/H_ii),  H = Hessian of -log L
  saddle (eigenvalue of the diagonal-normalised H < -1e-4, or H_ii <= 0): codelen = inf
  snap: each eigenvector of H with |v·θ| < √(12/λ), or with unresolved curvature (λ < 1e-4 v·diag(H)·v), zeroes the parameter it
  projects on most; the others are refitted; kept if nll + codelen falls, compulsory if H is degenerate. H stays the pre-snap one.
Here H comes from jax (central differences where that is not finite) on the 5000-point grid, and the refit is BFGS + Nelder-Mead.

θ is found from recorded fits: every recorded point is refitted with all parameters free (exact zeros are first moved to ±1e-3, ±0.1
and ±1). Two selections, as tier2_dl.py: detsel = lowest nll, then score; detmin = lowest nll + codelen among the refitted optima and
the recorded points. eigsel, eigmin: the same with ESR's snap_choice=2 (score2).
flrsel, flrmin: the rule adopted for the ranking (score3), ESR's full-Hessian length with the minimum applied per independent direction:
  codelen = Σ_m [log 2 + max(0, ½ log λ_m)],  λ_m = eigenvalues of S_ij = |θ_i||θ_j| H_ij/12
Equal to ESR's when every direction is resolved (λ_m >= 1), to the old rule when H is diagonal, and never below k log 2.
Addition to ESR's rule ('edge'): it rejects a fit whose best parameter value is exactly 0 at the edge of the valid region (e.g.
a1 = 0 in a0/(x(a1 + x)), a pole for a1 < 0) because the curvature there need not be positive. Such a parameter is treated as
already snapped: it is dropped and the rest scored by the same rule.
Run with cwd = analysis/:
    python det_score.py --src 'out_v2/*.jsonl' --tasks tasks.txt --chunk 1 --outdir det_v2            (tier-2 records)
    python det_score.py --src 'tier1/c{comp}_rs/*.jsonl' --tasks band.txt --chunk 20 --quick --outdir det_t1   (tier-1 records)
"""
import argparse, itertools, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import tier2_dl as D
import numpy as np
import jax, jax.numpy as jnp
import esr_lite, bakeoff2 as B, tier1 as T

EIG = 1e-4
SEL = ('flrsel', 'flrmin', 'detsel', 'detmin', 'eigsel', 'eigmin')
FLAT = 0.05   # negative curvature counts as unresolved if a 100% change of the parameters lowers nll by less than this


def corr_eigs(H):
    """(eigenvalues of the diagonal-normalised Hessian, unusable), test_all_fisher._correlation_eigenvalues"""
    H = 0.5 * (H + H.T)
    d = np.diag(H)
    if not np.all(np.isfinite(H)) or np.any(d < 0):
        return None, True
    on = d > 0
    nf = int(np.sum(~on))
    if not np.any(on):
        return np.zeros(len(d)), False
    if nf and np.any(np.sum(H[np.ix_(~on, on)] ** 2 / d[on], axis=1) > EIG * np.max(d)):
        return None, True
    b = H[np.ix_(on, on)]
    s = np.sqrt(np.diag(b))
    return np.concatenate([np.zeros(nf), np.linalg.eigvalsh(b / np.outer(s, s))]), False


def codelen_det(H, p, kept):
    if not np.any(kept):
        return 0.0
    A = 0.5 * (H + H.T)[np.ix_(kept, kept)]
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return np.inf
    with np.errstate(divide='ignore'):
        lt = np.maximum(np.log(np.abs(p[kept])), 0.5 * np.log(12.0 / np.diag(H)[kept]))
    return float(-len(lt) / 2 * math.log(3.0) + np.sum(np.log(np.diag(L))) + np.sum(lt))


def snap_mask(H, p):
    """(kept, degenerate), test_all_fisher._compute_snap_mask with snap_choice=1; H has passed the saddle test"""
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    e, _ = corr_eigs(H)
    b, steps = np.abs(V.T @ p), np.zeros(len(p))
    steps[w > 0] = b[w > 0] * np.sqrt(w[w > 0] / 12.0)
    sc = np.einsum('ij,i,ij->j', V, np.diag(H), V)
    with np.errstate(all='ignore'):
        bad = (steps < 1) | ~(np.where(sc > 0, w / sc, -np.inf) >= EIG)
    kept = np.ones(len(p), bool)
    kept[np.argmax(np.abs(V[:, bad]), axis=0)] = False
    return kept, bool(np.min(e) < EIG)


def hessian(h_ad, fb, p):
    """jax Hessian, or central differences (steps ~ σ_i/20) if any element is not finite; the flag says which"""
    H = np.asarray(h_ad(jnp.asarray(p)), float)
    if np.all(np.isfinite(H)):
        return H, False
    k, E = len(p), np.eye(len(p))
    d = np.array([D.fd_curv(fb, p, j) for j in range(k)])
    with np.errstate(all='ignore'):
        h = np.minimum(1e-3 * np.abs(p), 0.05 / np.sqrt(np.where(d > 0, d, 0)))
    H = np.diag(d)
    for i, j in itertools.combinations(range(k), 2):
        q = np.array([p + s * h[i] * E[i] + t * h[j] * E[j] for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
        H[i, j] = H[j, i] = np.asarray(fb(jnp.asarray(q))) @ [1, -1, -1, 1] / (4 * h[i] * h[j])
    return H, True


def score(H, p, nll0, refit):
    """ESR's rule at θ = p. refit(p, kept) -> (nll, p) with the dropped parameters held at 0"""
    out = lambda v, c, q, s: {'nll': v, 'codelen': c, 'total': v + c, 'params': [float(x) for x in q], 'status': s}  # noqa: E731
    e, unusable = corr_eigs(H)
    if unusable or np.min(e) < -EIG or np.any(np.diag(H) <= 0):
        on = p != 0
        if np.all(on):
            return out(nll0, np.inf, p, 'saddle')
        if not np.any(on):
            return out(nll0, 0.0, p, 'edge')
        def sub(q, kept):   # noqa: E306
            full_q = np.zeros(len(p))
            full_q[on] = q
            v, z = refit(full_q, None if kept is None else np.isin(np.arange(len(p)), np.flatnonzero(on)[kept]))
            return v, z[on]
        s = score(H[np.ix_(on, on)], p[on], nll0, sub)
        q = np.zeros(len(p))
        q[on] = s['params']
        return {**s, 'params': [float(x) for x in q], 'status': 'edge ' + s['status']}
    allk = np.ones(len(p), bool)
    kept, degen = snap_mask(H, p)
    full = out(nll0, codelen_det(H, p, allk), p, 'full')
    if np.all(kept):
        return full
    v, q = refit(np.where(kept, p, 0.0), kept)
    if not np.isfinite(v):   # largest subset of the flagged parameters that leaves a valid fit (no refit, as in ESR)
        drop = np.flatnonzero(~kept)
        for S in itertools.chain.from_iterable(itertools.combinations(drop, r) for r in range(len(drop) - 1, 0, -1)):
            kept = ~np.isin(np.arange(len(p)), S)
            q = np.where(kept, p, 0.0)
            v = refit(q, None)[0]
            if np.isfinite(v):
                break
        else:
            return out(nll0, np.inf, p, 'degenerate') if degen else full
    s = out(v, codelen_det(H, q, kept), q, 'snapped')
    return s if degen or s['total'] < full['total'] else full


def score2(H, p, nll0, val):
    """ESR's alternative snap_choice=2 (_score_projected_eigenbasis): directions, not parameters, are dropped, and the floor on
    log(|θ|/Δ) is applied per eigenvector of H, so every kept direction costs at least log 2"""
    on = p != 0
    e, unusable = corr_eigs(H)
    if unusable or np.min(e) < -EIG:
        if np.all(on) or not np.any(on):
            return {'nll': nll0, 'codelen': 0.0 if not np.any(on) else np.inf}
        def sub(q):   # noqa: E306
            f = np.zeros(len(p))
            f[on] = q
            return val(f)
        return score2(H[np.ix_(on, on)], p[on], nll0, sub)
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    b, sc = V.T @ p, np.einsum('ij,i,ij->j', V, np.diag(H), V)
    with np.errstate(all='ignore'):
        good = (w > 0) & (np.where(sc > 0, w / sc, -np.inf) >= EIG)
        steps = np.where(good, np.abs(b) * np.sqrt(np.where(w > 0, w, 0) / 12.0), 0.0)
    cl = lambda m: float(np.sum(math.log(2.0) + np.log(np.maximum(steps[m], 1.0))))  # noqa: E731
    kept, degen = good & (steps >= 1), bool(np.min(e) < EIG)
    full = {'nll': nll0, 'codelen': np.inf if degen else cl(good)}
    if np.array_equal(kept, good) and not degen:
        return full
    v = val(V @ np.where(kept, b, 0.0))
    if not np.isfinite(v):
        return full
    s = {'nll': v, 'codelen': cl(kept)}
    return s if degen or v + s['codelen'] < nll0 + full['codelen'] else full


def scaled_eigs(H, p):
    a = np.abs(p)
    S = a[:, None] * (0.5 * (H + H.T)) * a / 12.0
    return np.linalg.eigh(S) if np.all(np.isfinite(S)) else (np.full(len(p), np.nan), None)


def codelen_floor(H, p, kept):
    kept = kept & (p != 0)
    if not np.any(kept):
        return 0.0
    w, V = scaled_eigs(H[np.ix_(kept, kept)], p[kept])
    return np.inf if V is None else float(np.sum(math.log(2.0) + 0.5 * np.log(np.maximum(w, 1.0))))


def score3(H, p, nll0, refit):
    """Full Hessian with the minimum per independent direction. Parameters at exactly 0 are dropped. Snapping as in ESR, with 'less than
    one precision step' judged by λ_m < 1: each such direction zeroes the parameter it projects on most, the others are refitted, H stays
    the pre-snap one, kept only if nll + codelen falls (also for a degenerate H, whose cost is finite here)"""
    out = lambda v, c, q, s: {'nll': v, 'codelen': c, 'total': v + c, 'params': [float(x) for x in q], 'status': s}  # noqa: E731
    on = np.flatnonzero(p)
    if not len(on):
        return out(nll0, 0.0, p, 'zero')
    A = H[np.ix_(on, on)]
    w, V = scaled_eigs(A, p[on])
    if V is None:
        return out(nll0, np.inf, p, 'nonfinite')
    e, unusable = corr_eigs(A)
    if (unusable or np.min(e) < -EIG) and 6.0 * w[0] < -FLAT:
        return out(nll0, np.inf, p, 'saddle')
    full = out(nll0, codelen_floor(H, p, p != 0), p, 'full')
    if w[0] >= 1:
        return full
    drop = np.unique(on[np.argmax(np.abs(V[:, w < 1]), axis=0)])
    for S in itertools.chain.from_iterable(itertools.combinations(drop, r) for r in range(len(drop), 0, -1)):
        kept = (p != 0) & ~np.isin(np.arange(len(p)), S)
        q = np.where(kept, p, 0.0)
        v, q = refit(q, kept if len(S) == len(drop) else None)   # as in ESR, a smaller subset is only tried, without refit, if invalid
        if np.isfinite(v):
            s = out(v, codelen_floor(H, q, kept), q, 'snapped')
            return s if s['total'] < full['total'] else full
    return full


def starts(ps, k):
    """recorded points, distinct, with exact zeros moved off zero"""
    S = []
    for p in ps:
        z = np.flatnonzero(p == 0)
        fills = [()] if not len(z) else ([(f,) * len(z) for f in (1e-3, -1e-3, 0.1, -0.1, 1.0, -1.0)])
        for f in fills:
            q = p.copy()
            q[z] = f
            if all(np.max(np.abs(q - s) / (np.abs(s) + 1e-8)) > 1e-3 for s in S):
                S.append(q)
    return S


def cluster(eq, k, lik, lf, ps, rmax, quick):
    nll = D.make_nll(eq, lik, lf, rmax)
    ob = D.Obj(nll, k, D.N_F)
    h_ad = jax.jit(jax.hessian(lambda q: nll([q[i] for i in range(k)], D.N_F)))
    val = lambda p: T.value(nll, list(p), D.N_F) if np.isfinite(T.value(nll, list(p), D.N_V)) else np.inf  # noqa: E731

    def refit(p, kept):
        v = val(p)
        if kept is None or not np.any(kept):
            return v, p
        r = D.refine(nll, ob.fg, p)
        if r is None:
            return v, p
        q = r[1] if quick else D.polish(nll, r[1])
        return val(q), q

    opt = []
    for p in starts(ps, k):
        r = D.refine(nll, ob.fg, p)
        if r is not None:
            opt.append(r)
    opt += [(v, p) for v, p in ((val(p), p) for p in ps) if np.isfinite(v)]
    opt.sort(key=lambda t: t[0])
    if not opt:
        bad = {'nll': np.inf, 'codelen': np.inf, 'total': np.inf, 'params': None, 'status': 'invalid'}
        return dict.fromkeys(SEL, bad)
    q = opt[0][1] if quick else D.polish(nll, opt[0][1])
    top, seen = [(val(q), q)], []
    for v, p in top + opt:
        if len(seen) < (1 if quick else 6) and np.all(p != 0) and \
                all(np.max(np.abs(p - s) / (np.abs(s) + 1e-8)) > 1e-3 for _, s in seen):
            seen.append((v, p))
    if not seen or seen[0][0] > top[0][0] + 1e-6:   # the best fit has an exact zero no free refit improves on
        seen.insert(0, top[0])
    if not quick:   # the recorded points themselves, whose refit may have run away along a flat direction
        seen += [(v, p) for v, p in ((val(p), p) for p in ps) if np.isfinite(v)]
    res = []
    for v, p in seen:
        H, fd = hessian(h_ad, ob.fb, p)
        e, bad = corr_eigs(H)
        m2 = score2(H, p, v, val)
        res.append({**score(H, p, v, refit), 'flr': score3(H, p, v, refit), 'nll2': m2['nll'], 'codelen2': m2['codelen'], 'total2': m2['nll'] + m2['codelen'], 'fd': fd, 'mle': [float(x) for x in p], 'nll_mle': v,
                    'emin': None if bad else float(np.min(e)),
                    'H': [float(x) for x in H[np.triu_indices(k)]]})
    m = min(res, key=lambda r: r['total2'])
    f = min(res, key=lambda r: r['flr']['total'])
    keep = lambda r: {**r['flr'], **{s: r[s] for s in ('fd', 'mle', 'nll_mle', 'emin', 'H')}}  # noqa: E731
    return {'flrsel': keep(res[0]), 'flrmin': keep(f), 'detsel': res[0], 'detmin': min(res, key=lambda r: r['total']),
            'eigsel': {**res[0], 'nll': res[0]['nll2'], 'codelen': res[0]['codelen2'], 'total': res[0]['total2']},
            'eigmin': {**m, 'nll': m['nll2'], 'codelen': m['codelen2'], 'total': m['total2']}}


def points(rec, n, i):
    if 'clusters' in rec:
        c = rec['clusters'][n]
        P = [c[s]['params'] for s in ('nllsel', 'dlsel', 'dlfin')]
    else:
        P = [rec['params'][i]]
    return [np.array(p, float) for p in P if p is not None]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--chunk', type=int, default=1)
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--quick', action='store_true', help='detsel only, no Nelder-Mead')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--outdir', required=True)
    a = ap.parse_args()
    lines = [tuple(map(int, l.split())) for l in open(a.tasks) if l.strip()]
    t = int(os.environ.get('SLURM_ARRAY_TASK_ID', '1')) - 1
    tasks = lines[t * a.chunk:(t + 1) * a.chunk]
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, f'det_{t:04d}.jsonl')
    src = D.load_screen(a.src, set(tasks))
    names = open(f'{B.DATA}/cluster_names.txt').read().split()
    liks = [esr_lite.load_likelihood(n) for n in names]
    lfs = B.lensing_factors(names)
    done = {(r['comp'], r['idx']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    for key in tasks:
        if key in done or key not in src:
            continue
        rec, t0 = src[key], time.time()
        eq, k = esr_lite.get_eq_numpy(rec['fn'])
        new = {s: rec[s] for s in ('comp', 'idx', 'fn', 'k', 'aifeyn')}
        try:
            if k == 0:
                nl = float(rec['nll'] if 'params' in rec else rec['nllsel']['nll'])
                d = {'nll': nl, 'codelen': 0.0, 'DL': nl + rec['aifeyn']}
                new.update(dict.fromkeys(SEL, d), clusters={})
            else:
                res = [cluster(eq, k, lik, None if a.plain else lf, points(rec, n, i), a.rmax, a.quick)
                       for i, (n, lik, lf) in enumerate(zip(names, liks, lfs))]
                for s in SEL:
                    v, c = (float(sum(r[s][q] for r in res)) for q in ('nll', 'codelen'))
                    new[s] = {'nll': v, 'codelen': c, 'DL': v + c + rec['aifeyn']}
                new['clusters'] = dict(zip(names, res))
        except Exception as e:
            new.update(dict.fromkeys(SEL, {'DL': np.inf}), error=repr(e)[:300])
        new['seconds'] = time.time() - t0
        with open(out, 'a') as f:
            f.write(json.dumps(new) + '\n')
        print(*key, round(new['seconds'], 1), new['detsel'], flush=True)
