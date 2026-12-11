"""Certify convergence of the important results with a ~1000-restart budget per cluster
(matching the production pipeline's restart count), warm-started from the current best.

Targets: the top N_TOP distinct fits by DL_rank (algebraic rewrites -- same per-cluster
fit as a better-ranked row -- skipped), the best function at every complexity (Pareto),
and all standard profiles.

Per pass: reopt_top.work with 1000 random starts (+ stored + 10 jittered) at N=1000,
best 6 refined at N=5000, pinned-zero sub-models, NM polish, valid at N=20000.
Improvement = warm-start nll@5000 - pass nll@5000 (work never returns worse than a valid
warm start). CERTIFIED if a pass improves the total by < TOL; otherwise warm-start from
the improved fit and repeat (max MAX_PASSES). Improved fits get codelen + quad redone
(stage CERT / CERTP), and overnight.all_final() keeps the lower DL_rank.
Output: tables/certification.csv (+ mirrored).
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import reopt_top  # noqa: E402

N_TOP, N_RESTARTS, TOL, MAX_PASSES = 15, 1000, 0.01, 3
META = ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn')


def targets():
    import numpy as np
    funcs = overnight.all_final()
    ranked = sorted(funcs.values(), key=lambda r: r['DL_rank'])
    seen, top = set(), []
    for r in ranked:
        key = tuple(np.round(r['nll_final_clusters'], 2)) + (round(r['codelen_final'], 1),)
        if key in seen:
            continue
        seen.add(key)
        top.append(r)
        if len(top) == N_TOP:
            break
    chosen = {r['fn']: r for r in top}
    for comp in overnight.COMPS:   # Pareto: best per complexity
        rows = [funcs[r['fn']] for r in reopt_top.build_pool([comp], top=None) if r['fn'] in funcs]
        rows = [r for r in rows if math.isfinite(r['DL_rank'])]
        if rows:
            b = min(rows, key=lambda r: r['DL_rank'])
            chosen.setdefault(b['fn'], b)
    profs = list(overnight.all_final(profiles=True).values())
    return list(chosen.values()), profs


def best_states(profiles):
    """fn -> per-cluster best (UNPINNED) params from every *_converged.jsonl. The final
    records hold the MDL choice, where some params are pinned to 0 at a slightly higher
    nll; warm-starting from those would show a spurious 'improvement' in pass 1."""
    import glob
    best = {}
    for p in glob.glob(f'{overnight.OUT}/*_converged.jsonl'):
        for s in overnight.read_jsonl(p):
            if bool(s.get('is_profile')) != profiles:
                continue
            tot = sum(v for v in s['nll_fine_clusters'])
            if tot == tot and (s['fn'] not in best or tot < best[s['fn']][0]):
                best[s['fn']] = (tot, s['params'])
    return {fn: v[1] for fn, v in best.items()}


def certify(tag, recs, profiles=False):
    warm = best_states(profiles)
    rows = []
    for r in recs:
        row = {k: r[k] for k in META}
        row.update({'p_stored': [list(p) for p in warm.get(r['fn'], r['params'])],
                    'is_profile': r.get('is_profile', False), 'profile': r.get('profile')})
        rows.append(row)
    meta = {r['fn']: r for r in rows}
    hist = {r['fn']: [] for r in rows}
    last = {}
    active = list(rows)
    for it in range(1, MAX_PASSES + 1):
        path = f'{overnight.OUT}/{tag}_pass{it}.jsonl'
        overnight.log(f'  [{tag}] certification pass {it}: {len(active)} functions, {N_RESTARTS} restarts/cluster')
        overnight.run_pass(active, path, N_RESTARTS, seed0=50000 + 1000 * it)
        res = {o['fn']: o for o in overnight.read_jsonl(path)}
        nxt = []
        for r in active:
            o = res.get(r['fn'])
            if o is None:
                continue
            imp = o['nll_stored_fine'] - o['nll_fine'] if math.isfinite(o['nll_stored_fine']) else math.inf
            hist[r['fn']].append((o['nll_stored_fine'], o['nll_fine'], imp))
            if imp > TOL:
                last[r['fn']] = o
                r['p_stored'] = o['params']
                nxt.append(r)
        active = nxt
        if not active:
            break
    # improved fits: redo codelen + quad through the normal path
    states = {}
    for fn, o in last.items():
        m = meta[fn]
        s = {k: m[k] for k in META}
        s.update({'params': o['params'], 'nll_fine_clusters': o['per_cluster_nll_fine'],
                  'history': [h[1] for h in hist[fn]], 'nll_stored_fine': hist[fn][0][0], 'k': o['k'],
                  'converged': fn not in {r['fn'] for r in active},
                  'is_profile': m['is_profile'], 'profile': m['profile']})
        states[fn] = s
    if states:
        overnight.finalise(tag, states)
    return rows, hist, {r['fn'] for r in active}


def main():
    overnight.log('STAGE CERTIFY: 1000-restart convergence certification of the important results')
    funcs, _ = targets()
    out = []
    for tag, isp in (('CERT', False), ('CERTP', True)):
        if isp:
            # profiles last, and only after the profile continuation (resume_all.sh) is done,
            # so they are certified from their final continued fits
            import subprocess, time
            while subprocess.run(['pgrep', '-f', 'resume_all.sh'], capture_output=True).stdout.strip():
                time.sleep(60)
            recs = list(overnight.all_final(profiles=True).values())
        else:
            recs = funcs
        rows, hist, unconv = certify(tag, recs, isp)
        for r in rows:
            h = hist[r['fn']]
            out.append([r.get('profile') or '', r['comp'], r['fn'],
                        f'{h[0][0]:.3f}' if h else '', f'{min(x[1] for x in h):.3f}' if h else '',
                        f'{sum(x[2] for x in h if math.isfinite(x[2])):.3f}' if h else '', len(h),
                        'NO (still improving)' if r['fn'] in unconv else ('yes' if h else 'not run')])
    overnight.build_tables()
    with open(f'{overnight.TABLES}/certification.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['profile', 'complexity', 'function', 'nll@5000 before', 'nll@5000 after 1000-restart passes',
                    'total improvement', 'n_passes', 'certified (last pass improved < 0.01 nats)'])
        w.writerows(out)
    import shutil
    shutil.copy(f'{overnight.TABLES}/certification.csv', f'{overnight.MIRROR}/certification.csv')
    n_bad = sum(1 for o in out if o[-1].startswith('NO'))
    overnight.log(f'STAGE CERTIFY done: {len(out)} results checked, {n_bad} not certified')


if __name__ == '__main__':
    main()
