"""Best LIKELIHOOD per complexity (the -Delta logL curve of the Pareto plot), verified.

The DL-based re-optimisation picked functions by DL; the best-likelihood functions at a
complexity are often different (low nll, long codelen), and their STORED nll values were
never checked: the lowest stored nll per comp (~38-46 at comp 7-10, vs ~62 for the best
re-optimised) are pole-type forms like pow(Abs(a0/(a1 + x)),a2) that could be genuine or
fixed-grid artifacts.

  python likelihood_front.py screen [--n 30] [--workers 4]
      per comp 5-10: the N lowest stored-nll functions -> deep_screen.screen_work (stored
      params + random starts + pinned sub-models, ranked and validity-checked at N=5000)
      -> ~/clash_overnight/lik_front_screen.jsonl
  python3.12 likelihood_front.py quad [--top 5]
      adaptive-quadrature nll for the best --top per comp -> lik_front_quad.jsonl, and the
      verified table lik_front.csv (comp, fn, nll_stored, nll_5000, nll_quad, status)
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
COMPS = range(5, 11)


def screen(n, workers):
    import overnight
    import reopt_top
    import deep_screen
    path = f'{overnight.OUT}/lik_front_screen.jsonl'
    done = {o['fn'] for o in overnight.read_jsonl(path)}
    rows = []
    for comp in COMPS:
        pool = [r for r in reopt_top.build_pool([comp], top=None) if math.isfinite(r['nll'])]
        pool.sort(key=lambda r: r['nll'])
        rows += [dict(r) for r in pool[:n] if r['fn'] not in done]
    if not rows:
        return
    overnight.with_stored(rows)
    L = overnight.liks()
    overnight.WORKERS = workers
    overnight.log(f'LIK-FRONT screen: {len(rows)} lowest-stored-nll functions (comps 5-10) on {workers} workers')
    for k, o in enumerate(overnight.pool_map(deep_screen.screen_work, [(r, L, reopt_top.fn_seed(r['fn'], 9000)) for r in rows]), 1):
        overnight.append_jsonl(path, o)
        if k % 30 == 0 or k == len(rows):
            overnight.log(f'    lik_front_screen.jsonl: {k}/{len(rows)}')


def quad(top):
    import csv
    import esr_lite
    import reopt_top
    from quad_verify import quad_nll
    import check_numerical_stability as cns
    W = os.path.expanduser('~/clash_overnight')
    names = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cluster_names.txt')).read().splitlines()
    liks = [esr_lite.load_likelihood(n) for n in names]
    S = [json.loads(l) for l in open(f'{W}/lik_front_screen.jsonl') if l.strip()]
    out = []
    for comp in COMPS:
        cand = sorted([s for s in S if s['comp'] == comp and math.isfinite(s['nll_screen'])],
                      key=lambda s: s['nll_screen'])[:top]
        for s in cand:
            import signal

            def _alarm(signum, frame):
                raise TimeoutError
            signal.signal(signal.SIGALRM, _alarm)
            eq, k = reopt_top.get_eq(s['fn'])
            q, timed_out = 0.0, False
            for c in range(len(liks)):
                signal.alarm(60)   # quadgk can hang on pole-type forms
                try:
                    q += quad_nll(eq, *liks[c], s['params'][c][:k])
                except TimeoutError:
                    timed_out = True
                    break
                finally:
                    signal.alarm(0)
            if timed_out:
                q, status = math.nan, 'UNVERIFIED'
            else:
                status = 'OK' if math.isfinite(q) and not cns.flagged(s['nll_screen'], q, cns.CONFIRM_ABS_TOL,
                                                                      cns.CONFIRM_REL_TOL) else 'GRID-ART'
            out.append({'comp': comp, 'fn': s['fn'], 'nll_stored': s['nll'], 'nll_5000': s['nll_screen'],
                        'nll_quad': q, 'status': status, 'params': s['params']})
            print(f"comp {comp:2d}  stored {s['nll']:8.2f}  @5000 {s['nll_screen']:8.2f}  quad {q:8.2f}  {status:8s} {s['fn']}",
                  flush=True)
    with open(f'{W}/lik_front_quad.jsonl', 'w') as f:
        for o in out:
            f.write(json.dumps(o) + '\n')
    for d in (f'{W}/tables', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_sqrt_grid/overnight/tables')):
        with open(f'{d}/lik_front.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['comp', 'function', 'nll_stored', 'nll@5000_rescreened', 'nll_quad', 'status'])
            for o in out:
                w.writerow([o['comp'], o['fn'], f"{o['nll_stored']:.3f}", f"{o['nll_5000']:.3f}",
                            f"{o['nll_quad']:.3f}", o['status']])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['screen', 'quad'])
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.cmd == 'screen':
        screen(a.n, a.workers)
    else:
        quad(a.top)
