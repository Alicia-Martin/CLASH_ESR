"""Tier-2 refit of screened CLASH functions: the careful optimiser and the snapped ESR code length.

Per function and cluster (objective as tier1.py: reduced shear with Σ truncated at --rmax Mpc, or --plain):
  search  DIRECT on log10|θ| ∈ [-6, 10] per sign pattern (maxfun 3000) with MIGHTEE's start set, BFGS +
          Nelder-Mead from each start (bakeoff2 'ref'); 20 random + --unit near-unit starts (tier1.py);
          the tier-1 best point of this cluster; zero-pinned sub-models of the best; then BFGS from every
          other cluster's best (cross-cluster). All at N = 1000.
  finish  BFGS at N = 5000 on the 5 best distinct candidates, Nelder-Mead polish, valid at N = 20000
  score   codelen_lite.best_description at N = 5000 (match.py codelen + snapping, valid at N = 20000)
DL = Σ nll + Σ codelen + aifeyn (min over representations). Run with cwd = analysis/.

    python tier2.py --lib .../core_maths --tasks band.txt --screen 'tier1/c*_rs/*.jsonl' --out t2/rs_0000.jsonl
band.txt: one "comp idx" per line (select_band.py writes them).
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import argparse, glob, json, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import esr_lite, codelen_lite
import bakeoff2 as B
import tier1 as T

N_S, N_F, N_V = 1000, 5000, 20000
PLAIN_NLL, PLAIN_EVAL = esr_lite.nll_jax, esr_lite.eval_nll


def score(eq, k, lik, nll, p):
    """snapped description at p, with esr_lite's evaluators pointed at this objective"""
    esr_lite.nll_jax = lambda eq_, x_, y_, L_, q, N: nll([q[i] for i in range(k)], N)
    esr_lite.eval_nll = lambda eq_, x_, y_, L_, q, N, dtype=None: T.value(nll, list(q), N)
    try:
        b = codelen_lite.best_description(eq, k, lik, p, N_F, N_V)
        return {'nll': float(b['nll']), 'codelen': float(b['codelen']), 'params': [float(v) for v in b['params']],
                'pinned': [int(j) for j in b['pinned']]}
    except Exception as e:
        return {'nll': np.inf, 'codelen': np.inf, 'params': None, 'pinned': [], 'error': repr(e)[:200]}
    finally:
        esr_lite.nll_jax, esr_lite.eval_nll = PLAIN_NLL, PLAIN_EVAL


def refit(fn, liks, lfs, rmax, screen_params, a, seed):
    eq, k = esr_lite.get_eq_numpy(fn)
    nlls = [T.make_nll(eq, lik, lf, rmax) for lik, lf in zip(liks, lfs)]
    if k == 0:
        out = []
        for lik, nll in zip(liks, nlls):
            v = T.value(nll, [], N_F) if np.isfinite(T.value(nll, [], N_V)) else np.inf
            out.append({'nll': v, 'codelen': 0.0, 'params': [], 'pinned': []})
        return k, out, 0, {}
    rng, rng_u = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    da = types.SimpleNamespace(maxfun=a.maxfun, nstarts=0, nm='always')
    stats = {'nm_runs': 0, 'nm_wins': 0}
    obs = [B.Obj(nll, k, N_S) for nll in nlls]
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
    out = []
    for lik, nll, c in zip(liks, nlls, cands):
        v, p = B.finish(nll, lik, c)
        out.append(score(eq, k, lik, nll, p) if p is not None else
                   {'nll': np.inf, 'codelen': np.inf, 'params': None, 'pinned': []})
    return k, out, int(sum(ob.n for ob in obs)), stats


def load_screen(pattern):
    sc = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            r = json.loads(l)
            sc[(r['comp'], r['idx'])] = r
    return sc


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True, help='.../function_library/core_maths')
    ap.add_argument('--tasks', required=True, help='file of "comp idx" lines')
    ap.add_argument('--screen', default=None, help='glob of tier-1 jsonl files (cluster starts)')
    ap.add_argument('--maxfun', type=int, default=3000)
    ap.add_argument('--random', type=int, default=20)
    ap.add_argument('--unit', type=int, default=5)
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    tasks = [tuple(map(int, l.split())) for l in open(a.tasks) if l.strip()]
    sc = load_screen(a.screen) if a.screen else {}
    names = open(f'{B.DATA}/cluster_names.txt').read().split()
    liks = [esr_lite.load_likelihood(n) for n in names]
    lfs = [None] * len(names) if a.plain else B.lensing_factors(names)
    uniq, aif = {}, {}
    done = {(json.loads(l)['comp'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
    for comp, i in tasks:
        if (comp, i) in done:
            continue
        if comp not in uniq:
            uniq[comp] = open(f'{a.lib}/compl_{comp}/unique_equations_{comp}.txt').read().splitlines()
            aif[comp] = np.loadtxt(f'{a.lib}/compl_{comp}/aifeyn_unique_{comp}.txt')
        fn, t0 = uniq[comp][i], time.time()
        s = sc.get((comp, i))
        try:
            k, res, nfev, stats = refit(fn, liks, lfs, a.rmax, s['params'] if s else None, a, 1000 * comp + i)
        except Exception as e:
            k, res, nfev, stats = -1, [], 0, {'error': repr(e)[:200]}
        nll = float(sum(r['nll'] for r in res)) if res else np.inf
        cl = float(sum(r['codelen'] for r in res)) if res else np.inf
        dl = nll + cl + aif[comp][i] if np.isfinite(nll + cl) else np.inf
        rec = {'comp': comp, 'idx': i, 'fn': fn, 'k': int(k), 'aifeyn': float(aif[comp][i]), 'nll': nll, 'codelen': cl,
               'DL': float(dl), 'clusters': dict(zip(names, res)), 'nfev': nfev, 'seconds': time.time() - t0,
               'screen_DL': s['DL'] if s else None, 'objective': 'plain' if a.plain else f'rs_rmax{a.rmax:g}',
               'args': {kk: vars(a)[kk] for kk in ('maxfun', 'random', 'unit')}, **stats}
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('done', comp, i, round(rec['seconds'], 1), round(dl, 2), flush=True)
