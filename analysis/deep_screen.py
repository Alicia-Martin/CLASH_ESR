"""Deep screen: cheap re-optimisation far down the reported ranking, to catch functions
whose stored fit was badly under-converged (B3, reported ranks 200-300: 24/95 improved by
>5 nats; reported #145 ended #22). Full overnight.py treatment costs ~3.5 h per 100
functions; this costs ~1 min per function.

Per function, per cluster: BFGS (jitted, N=1000) from the stored params + N_RANDOM random
starts; best valid one re-scored at N=5000 with the validity-checked evaluator.
DL_screen = nll_screen@5000 + stored codelen + ayfeyn (stored codelen is biased LOW --
match.py snapping quirk -- so DL_screen errs towards promoting, i.e. the safe side).

  python deep_screen.py calibrate [--workers N]
      screen the B2+B3 functions (final DL known) -> screen_calib.jsonl, and print the
      threshold T that would have promoted every one that reached the final top 50
  python deep_screen.py screen --from 300 --to 3000 [--workers N]
      screen reported ranks [from, to) not yet re-optimised -> screen.jsonl
  python deep_screen.py promote --threshold T
      full overnight.py treatment (converge + codelen + quad) for screened DL < T,
      warm-started from the screen's params; stage tag D1; tables rebuilt
All resumable; working files in overnight.OUT (~/clash_overnight).
"""
import argparse
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402  (sets single-thread env before numpy/jax)
import reopt_top  # noqa: E402

N_SCREEN, N_RANDOM, BFGS_MAXITER = 1000, 8, 300
PROMOTE_CHUNK = 40


def screen_work(args):
    row, liks, seed = args
    import numpy as np
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    import esr_lite
    eq, k = reopt_top.get_eq(row['fn'])
    rng = np.random.default_rng(seed)
    tot, params = 0.0, []
    for c, (x, y, L) in enumerate(liks):
        vg = jax.jit(jax.value_and_grad(lambda q: esr_lite.nll_jax(eq, x, y, L, q, N_SCREEN)))

        def fg(q):
            try:
                v, g = vg(jnp.array(q))
                v = float(v)
                g = np.nan_to_num(np.array(g), nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                return 1e12, np.zeros(k)
            return (v, g) if np.isfinite(v) else (1e12, np.zeros(k))

        p0 = list(row['p_stored'][c][:k])
        # Candidates are RANKED at N_FINE (jitted), not at N_SCREEN: stored params were
        # optimised on the original N=1000 grid and can exploit it (calibration: they beat
        # the honest pinned fit at N=1000 and blow up at N=5000). The winner must also
        # pass the validity-checked evaluator at N_FINE.
        f5 = jax.jit(lambda q: esr_lite.nll_jax(eq, x, y, L, q, reopt_top.N_FINE))
        cands = [p0]
        starts = [p0] + [list(10 ** rng.uniform(-4, 4, k) * rng.choice([-1, 1], k)) for _ in range(N_RANDOM)]
        for s0 in starts:
            try:
                cands.append(list(minimize(fg, np.array(s0, float), jac=True, method='BFGS',
                                           options={'maxiter': BFGS_MAXITER, 'gtol': 1e-5}).x))
            except Exception:
                pass

        def rank5(q):
            try:
                v = float(f5(jnp.array(q, dtype=float)))
            except Exception:
                return np.inf
            return v if np.isfinite(v) else np.inf

        best_unpinned = min(cands, key=rank5)
        # Pinned-zero sub-models: calibration showed the screen missing functions whose
        # honest fit collapses to a lower-complexity form (e.g. a0/((a1+x)*(a2+x)) ->
        # a0/x**2 with a1=a2=0): unpinned, the near-zero params are invalid in some
        # cluster and the screen scored them at DL ~500-54000 instead of ~159.
        for r in range(1, k):
            for S in itertools.combinations(range(k), r):
                keep = [j for j in range(k) if j not in S]
                refit = (r == 1 or len(keep) == 1)   # cheap refits only (1 pinned or 1 left)
                if refit:
                    kidx = jnp.array(keep)
                    vgp = jax.jit(jax.value_and_grad(
                        lambda fr, kidx=kidx: esr_lite.nll_jax(eq, x, y, L, jnp.zeros(k).at[kidx].set(fr), N_SCREEN)))

                    def fgp(fr, vgp=vgp, nk=len(keep)):
                        try:
                            v, g = vgp(jnp.array(fr))
                            v = float(v)
                            g = np.nan_to_num(np.array(g), nan=0.0, posinf=0.0, neginf=0.0)
                        except Exception:
                            return 1e12, np.zeros(nk)
                        return (v, g) if np.isfinite(v) else (1e12, np.zeros(nk))
                for base in (best_unpinned, p0):
                    q0 = [0.0 if j in S else base[j] for j in range(k)]
                    cands.append(q0)
                    if refit:
                        try:
                            fr = minimize(fgp, np.array([q0[j] for j in keep], float), jac=True,
                                          method='BFGS', options={'maxiter': BFGS_MAXITER, 'gtol': 1e-5}).x
                            q1 = [0.0] * k
                            for j, v in zip(keep, fr):
                                q1[j] = float(v)
                            cands.append(q1)
                        except Exception:
                            pass
        order = sorted(range(len(cands)), key=lambda i: rank5(cands[i]))
        v5, best_q = np.inf, p0
        for i in order[:5]:
            v = esr_lite.eval_nll(eq, x, y, L, cands[i], reopt_top.N_FINE)
            if v < v5:
                v5, best_q = v, cands[i]
        tot += v5
        params.append([float(v) for v in best_q])
    out = {key: row[key] for key in ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn')}
    out.update({'nll_screen': tot, 'params': params,
                'DL_screen': tot + row['codelen'] + row['ayfeyn'] if math.isfinite(tot) else math.inf})
    return out


def codelen_work(args):
    """Recomputed codelen at the screened params (codelen_lite, Fisher at that point; no
    pinned-subset search): the stored codelen can be off by >10 nats."""
    o, liks = args
    import codelen_lite
    eq, k = reopt_top.get_eq(o['fn'])
    cl = 0.0
    for c, lik in enumerate(liks):
        try:
            cl += codelen_lite.ClusterModel(eq, k, lik, reopt_top.N_FINE).codelen(o['params'][c][:k])
        except Exception:
            cl = math.inf
            break
    o = dict(o)
    o['codelen_screen'] = cl if cl == cl else math.inf
    o['DL_screen2'] = o['nll_screen'] + o['codelen_screen'] + o['ayfeyn']
    return o


def add_codelen(src, workers):
    dst = src.replace('.jsonl', '_cl.jsonl')
    done = {o['fn'] for o in overnight.read_jsonl(dst)}
    todo = [o for o in overnight.read_jsonl(src) if o['fn'] not in done]
    if not todo:
        return
    overnight.WORKERS = workers
    overnight.log(f'SCREEN-CODELEN {os.path.basename(src)}: {len(todo)} functions on {workers} workers')
    L = overnight.liks()
    for n, o in enumerate(overnight.pool_map(codelen_work, [(o, L) for o in todo]), 1):
        overnight.append_jsonl(dst, o)
        if n % 50 == 0 or n == len(todo):
            overnight.log(f'    {os.path.basename(dst)}: {n}/{len(todo)}')


def run_screen(rows, path, workers):
    done = {o['fn'] for o in overnight.read_jsonl(path)}
    todo = [r for r in rows if r['fn'] not in done]
    if not todo:
        return
    overnight.with_stored(todo)
    L = overnight.liks()
    overnight.WORKERS = workers
    overnight.log(f'SCREEN {os.path.basename(path)}: {len(todo)} functions on {workers} workers')
    for n, o in enumerate(overnight.pool_map(screen_work, [(r, L, reopt_top.fn_seed(r['fn'], 7000)) for r in todo]), 1):
        overnight.append_jsonl(path, o)
        if n % 50 == 0 or n == len(todo):
            overnight.log(f'    {os.path.basename(path)}: {n}/{len(todo)}')


def calibrate(workers):
    finals = overnight.all_final()
    tags = {}
    for tag in ('B2', 'B3'):
        for o in overnight.read_jsonl(f'{overnight.OUT}/{tag}_quad.jsonl'):
            tags[o['fn']] = tag
    full = {r['fn']: r for r in reopt_top.build_pool(overnight.COMPS, top=None)}
    rows = [dict(full[fn]) for fn in tags if fn in full]
    path = f'{overnight.OUT}/screen_calib.jsonl'
    run_screen(rows, path, workers)
    ranked = sorted(finals.values(), key=lambda r: r['DL_rank'])
    cut50 = ranked[49]['DL_rank']
    sc = {o['fn']: o for o in overnight.read_jsonl(path)}
    hits = [(sc[fn]['DL_screen'], finals[fn]['DL_rank'], fn) for fn in sc if finals.get(fn, {}).get('DL_rank', math.inf) <= cut50 + 5]
    T = max(h[0] for h in hits) + 2.0 if hits else math.inf
    lines = [f'calibration: final #50 DL = {cut50:.2f}; {len(hits)} B2/B3 functions with final DL <= #50 + 5',
             f'  their DL_screen ranges up to {max(h[0] for h in hits):.2f} -> threshold T = max + 2 = {T:.2f}']
    lines += [f'    screen {a:7.2f}  final {b:7.2f}  {fn}' for a, b, fn in sorted(hits)]
    n_prom = sum(o['DL_screen'] < T for o in sc.values())
    lines.append(f'  T would have promoted {n_prom}/{len(sc)} of the calibration set')
    for l in lines:
        overnight.log(l)
    with open(f'{overnight.OUT}/screen_threshold.txt', 'w') as f:
        f.write(f'{T}\n' + '\n'.join(lines) + '\n')
    return T


def screen(lo, hi, workers):
    # never two screens appending to the same file: wait for any other running screen
    import subprocess
    import time
    while True:
        out = subprocess.run(['pgrep', '-f', 'deep_screen.py screen'], capture_output=True, text=True).stdout
        if not [p for p in out.split() if int(p) != os.getpid()]:
            break
        time.sleep(60)
    finals = overnight.all_final()
    full = reopt_top.build_pool(overnight.COMPS, top=None)
    rows = [dict(r) for r in full[lo:hi] if r['fn'] not in finals]
    run_screen(rows, f'{overnight.OUT}/screen.jsonl', workers)


def promote(T, workers):
    finals = overnight.all_final()
    cands = [o for o in overnight.read_jsonl(f'{overnight.OUT}/screen.jsonl')
             if o['DL_screen'] < T and o['fn'] not in finals]
    overnight.log(f'PROMOTE: {len(cands)} screened functions with DL_screen < {T:.2f}')
    if not cands:
        return
    # most promising first, in chunks that are each fully finished (converge + codelen +
    # quad + tables) -- so an interrupted night still leaves the best candidates done
    cands.sort(key=lambda o: o['DL_screen'])
    overnight.WORKERS = workers
    for ci in range(0, len(cands), PROMOTE_CHUNK):
        tag = f'D{ci // PROMOTE_CHUNK + 1}'
        rows = []
        for o in cands[ci:ci + PROMOTE_CHUNK]:
            r = {k: o[k] for k in ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn')}
            r['p_stored'] = o['params']
            rows.append(r)
        overnight.log(f'PROMOTE {tag}: {len(rows)} functions, DL_screen {cands[ci]["DL_screen"]:.2f}'
                      f'..{cands[min(ci + PROMOTE_CHUNK, len(cands)) - 1]["DL_screen"]:.2f}')
        st = overnight.converge(tag, rows)
        overnight.finalise(tag, st)
        ranked, _ = overnight.build_tables()
        top50 = {r['fn'] for r in ranked[:50]}
        entered = [r['fn'] for r in rows if r['fn'] in top50]
        overnight.log(f'PROMOTE {tag} done: {len(entered)} entered the top 50: {entered[:10]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calibrate', 'screen', 'promote', 'codelen'])
    ap.add_argument('--from', dest='lo', type=int, default=300)
    ap.add_argument('--to', dest='hi', type=int, default=3000)
    ap.add_argument('--threshold', default='auto')
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    if a.cmd == 'codelen':
        for name in ('screen_calib', 'screen'):
            add_codelen(f'{overnight.OUT}/{name}.jsonl', a.workers)
    elif a.cmd == 'calibrate':
        calibrate(a.workers)
    elif a.cmd == 'screen':
        screen(a.lo, a.hi, a.workers)
    else:
        T = float(open(f'{overnight.OUT}/screen_threshold.txt').readline()) if a.threshold == 'auto' else float(a.threshold)
        promote(T, a.workers)


if __name__ == '__main__':
    main()
