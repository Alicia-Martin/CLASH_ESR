"""Honest re-score of GRID-ART functions from overnight.py (fixed-grid optimum exploits
the grid; quad disagrees). Their DL_rank so far = quad nll at the GRID-optimal params,
an upper bound. Here, per cluster, every pinned-zero sub-model (refit on the grid) is
re-scored by ADAPTIVE QUADRATURE + codelen and the minimum is kept -- e.g. the
mass-sheet family a0 + a1/x**2 should fall back to a1/x**2 (offset 0) instead of
keeping its grid-exploiting offset. Still an upper bound (no quad-based optimisation),
but a much tighter one.

Run with the quadax Python:  python3.12 rescore_gridart.py [WORKERS]
Writes overnight/GRIDART_quad.jsonl (same record format; status 'GRID-ART-rescored');
overnight.all_final() picks the lower DL_rank automatically.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import glob
import itertools
import json
import math
import multiprocessing as mp
import sys

CLASH = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('RESCORE_OUT', f'{CLASH}/results_sqrt_grid/overnight')
sys.path.insert(0, CLASH)
_LIKS = None


def _init():
    global _LIKS
    sys.path.insert(0, CLASH)
    import esr_lite
    names = open(f'{CLASH}/cluster_names.txt').read().splitlines()
    _LIKS = [esr_lite.load_likelihood(n) for n in names]


def work(rec):
    import numpy as np
    import codelen_lite
    import reopt_top
    from quad_verify import quad_nll
    eq, k = reopt_top.get_eq(rec['fn'])
    nq, cl, P, pinned = [], [], [], []
    for c, lik in enumerate(_LIKS):
        p = [float(v) for v in rec['params'][c][:k]]
        model = codelen_lite.ClusterModel(eq, k, lik, reopt_top.N_FINE)
        free = [j for j in range(k) if p[j] != 0]
        cands = [(p, [])]
        for r in range(1, len(free) + 1):
            for S in itertools.combinations(free, r):
                q0 = [0.0 if j in S else p[j] for j in range(k)]
                cands.append((q0, list(S)))
                if r < len(free):
                    cands.append((codelen_lite._refit_with_zeros(model, q0, S), list(S)))
        best = (math.inf, math.inf, math.inf, p, [])
        for q, S in cands:
            v = quad_nll(eq, *lik, q)
            if not np.isfinite(v):
                continue
            c_len = model.codelen(q)
            if v + c_len < best[0]:
                best = (v + c_len, v, c_len, q, S)
        nq.append(best[1])
        cl.append(best[2])
        P.append([float(v) for v in best[3]])
        pinned.append(best[4])
    out = dict(rec)
    out.update({'params': P, 'pinned': pinned, 'nll_quad_clusters': nq, 'codelen_clusters': cl,
                'nll_quad': float(sum(nq)), 'codelen_final': float(sum(cl))})
    out['DL_quad'] = out['nll_quad'] + out['codelen_final'] + rec['ayfeyn']
    out['DL_rank'] = out['DL_quad'] if math.isfinite(out['DL_quad']) else math.inf
    out['status'] = 'GRID-ART-rescored'
    return out


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    dst = f'{OUT}/GRIDART_quad.jsonl'
    done = set()
    if os.path.exists(dst):
        done = {json.loads(l)['fn'] for l in open(dst) if l.strip()}
    todo, seen = [], set()
    for qp in sorted(glob.glob(f'{OUT}/*_quad.jsonl')):
        if qp == dst:
            continue
        for l in open(qp):
            r = json.loads(l)
            if r.get('status') == 'GRID-ART' and r['fn'] not in done and r['fn'] not in seen:
                todo.append(r)
                seen.add(r['fn'])
    print(f'{len(todo)} GRID-ART functions to re-score', flush=True)
    with mp.get_context('spawn').Pool(nw, initializer=_init) as p, open(dst, 'a') as f:
        for n, rec in enumerate(p.imap_unordered(work, todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f"{n}/{len(todo)} DL_rank {rec['DL_rank']:.2f}  {rec['fn']}", flush=True)


if __name__ == '__main__':
    main()
