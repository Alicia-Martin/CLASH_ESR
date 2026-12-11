"""Adaptive-quadrature (ground truth) check for overnight.py's final params.
Run with the Python that has quadax:  python3.12 overnight_quad.py IN.jsonl OUT.jsonl WORKERS
Resumable (skips functions already in OUT). Adds nll_quad, DL_quad, status, DL_rank:
  OK        quad total agrees with the fixed-grid nll_final (check_numerical_stability's
            CONFIRM tolerances) -> DL_rank = DL_final
  GRID-ART  disagrees -> DL_rank = DL_quad (fixed-grid optimum scored honestly: upper bound)
  INVALID   either is inf -> DL_rank = inf
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
import json
import math
import multiprocessing as mp
import sys

CLASH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CLASH)

_LIKS = None


def _init():
    global _LIKS
    sys.path.insert(0, CLASH)
    import esr_lite
    names = open(f'{CLASH}/cluster_names.txt').read().splitlines()
    _LIKS = [esr_lite.load_likelihood(n) for n in names]


QUAD_TIMEOUT_S = 120  # per cluster; quadgk can hang on pathological forms (seen at comp 3)


def _alarm(signum, frame):
    raise TimeoutError


def work(rec):
    import signal
    import check_numerical_stability as cns
    from quad_verify import quad_nll
    import reopt_top
    eq, k = reopt_top.get_eq(rec['fn'])
    signal.signal(signal.SIGALRM, _alarm)
    q, timed_out = 0.0, False
    for c, lik in enumerate(_LIKS):
        if not math.isfinite(rec['nll_final_clusters'][c]):
            q += math.inf
            continue
        signal.alarm(QUAD_TIMEOUT_S)
        try:
            q += quad_nll(eq, *lik, rec['params'][c][:k])
        except TimeoutError:
            timed_out = True
            break
        finally:
            signal.alarm(0)
    rec['nll_quad'] = math.nan if timed_out else q
    rec['DL_quad'] = rec['nll_quad'] + rec['codelen_final'] + rec['ayfeyn']
    if timed_out:
        # adaptive quadrature could not finish: fixed-grid result stands but is unverified
        rec['status'], rec['DL_rank'] = 'UNVERIFIED', rec['DL_final']
    elif not (math.isfinite(rec['nll_final']) and math.isfinite(q)):
        rec['status'], rec['DL_rank'] = 'INVALID', math.inf
    elif cns.flagged(rec['nll_final'], q, cns.CONFIRM_ABS_TOL, cns.CONFIRM_REL_TOL):
        rec['status'], rec['DL_rank'] = 'GRID-ART', rec['DL_quad']
    else:
        rec['status'], rec['DL_rank'] = 'OK', rec['DL_final']
    return rec


def main():
    src, dst, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    done = set()
    if os.path.exists(dst):
        done = {json.loads(l)['fn'] for l in open(dst) if l.strip()}
    todo = [json.loads(l) for l in open(src) if l.strip()]
    todo = [r for r in todo if r['fn'] not in done]
    with mp.get_context('spawn').Pool(nw, initializer=_init) as p, open(dst, 'a') as f:
        for n, rec in enumerate(p.imap_unordered(work, todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f"{n}/{len(todo)} {rec['status']:8s} {rec['DL_rank']:.2f} {rec['fn']}", flush=True)


if __name__ == '__main__':
    main()
