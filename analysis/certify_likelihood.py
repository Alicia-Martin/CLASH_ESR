"""1000-restart certification of the BEST-LIKELIHOOD function(s) at each complexity (the
-Delta logL curve of the Pareto plot); certify.py only covered the best-DL functions.

Targets per comp 5-10: the lowest-nll function and any within WITHIN nats of it, from
(a) re-optimised functions (best unpinned fit, quad-confirmed) and (b) the verified
likelihood-front screen (lik_front_quad.jsonl, status OK). Profiles are already certified.
Passes of reopt_top.work (1000 restarts/cluster, warm-started from the best fit) repeat
until a pass improves the total -logL by < TOL (max MAX_PASSES). The per-cluster best is
written as LIKC_converged.jsonl, which plot_pareto_paper_style.py picks up automatically.
Run with REOPT_STAGEA_MAXITER=150 REOPT_STAGEA_GTOL=1e-4 (cheap stage-A, as certify.py).
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import reopt_top  # noqa: E402
import plot_pareto_paper_style as pp  # noqa: E402

COMPS, WITHIN, N_RESTARTS, TOL, MAX_PASSES = range(5, 11), 1.0, 1000, 0.01, 3


def targets():
    finals = overnight.all_final()
    nll_fn = pp.best_unpinned_nll(False)
    best_params = {}
    import glob
    for p in glob.glob(f'{overnight.OUT}/*_converged.jsonl'):
        for s in overnight.read_jsonl(p):
            if s.get('is_profile'):
                continue
            t = sum(s['nll_fine_clusters'])
            if t == t and t <= nll_fn.get(s['fn'], math.inf) + 1e-9:
                best_params[s['fn']] = s['params']
    lik = {o['fn']: o for o in overnight.read_jsonl(f'{overnight.OUT}/lik_front_quad.jsonl') if o['status'] == 'OK'}
    rows = []
    for comp in COMPS:
        pool = {r['fn']: r for r in reopt_top.build_pool([comp], top=None)}
        cands = []
        for fn, r in pool.items():
            rec = finals.get(fn)
            if rec is not None and rec['status'] == 'OK' and fn in nll_fn:
                cands.append((nll_fn[fn], fn, best_params.get(fn, rec['params'])))
            if fn in lik and lik[fn]['comp'] == comp:
                cands.append((lik[fn]['nll_5000'], fn, lik[fn]['params']))
        if not cands:
            continue
        lo = min(c[0] for c in cands)
        seen = set()
        for v, fn, params in sorted(cands):
            if v > lo + WITHIN or fn in seen:
                continue
            seen.add(fn)
            r = dict(pool[fn])
            r['p_stored'] = [list(p) for p in params]
            rows.append(r)
            overnight.log(f'  LIKC target comp {comp}: nll {v:.3f}  {fn}')
    return rows


def main():
    overnight.log('STAGE LIKC: 1000-restart certification of the best-likelihood functions per complexity')
    rows = targets()
    hist, last = {r['fn']: [] for r in rows}, {}
    active = list(rows)
    for it in range(1, MAX_PASSES + 1):
        path = f'{overnight.OUT}/LIKC_pass{it}.jsonl'
        overnight.log(f'  [LIKC] pass {it}: {len(active)} functions, {N_RESTARTS} restarts/cluster')
        overnight.run_pass(active, path, N_RESTARTS, seed0=70000 + 1000 * it)
        res = {o['fn']: o for o in overnight.read_jsonl(path)}
        nxt = []
        for r in active:
            o = res.get(r['fn'])
            if o is None:
                continue
            imp = o['nll_stored_fine'] - o['nll_fine'] if math.isfinite(o['nll_stored_fine']) else math.inf
            hist[r['fn']].append((o['nll_stored_fine'], o['nll_fine'], imp))
            last[r['fn']] = o
            if imp > TOL:
                r['p_stored'] = o['params']
                nxt.append(r)
        active = nxt
        if not active:
            break
    with open(f'{overnight.OUT}/LIKC_converged.jsonl', 'w') as f:
        for r in rows:
            o = last.get(r['fn'])
            if o is None:
                continue
            f.write(json.dumps({'fn': r['fn'], 'comp': r['comp'], 'params': o['params'],
                                'nll_fine_clusters': o['per_cluster_nll_fine'],
                                'history': [h[1] for h in hist[r['fn']]],
                                'certified': r['fn'] not in {a['fn'] for a in active},
                                'is_profile': False}) + '\n')
    for r in rows:
        h = hist[r['fn']]
        if h:
            overnight.log(f"  LIKC comp {r['comp']}: {h[0][0]:.3f} -> {min(x[1] for x in h):.3f} "
                          f"({len(h)} passes, {'certified' if h[-1][2] <= TOL else 'NOT certified'})  {r['fn']}")
    overnight.log('STAGE LIKC done')


if __name__ == '__main__':
    main()
