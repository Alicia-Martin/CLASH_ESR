"""Continue optimising the standard profiles that hit overnight.py's pass limit
(converged=False in PROFILES_converged.jsonl), warm-started from their best per-cluster
params, until a pass improves the total nll by < 0.01 (max 8 more passes). Then codelen +
quad + table rebuild; all_final(profiles=True) keeps whichever record has the lower DL_rank.
Run after overnight.py has exited (uses all cores).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402  (sets thread env vars before numpy/jax)


def main():
    states = overnight.read_jsonl(f'{overnight.OUT}/PROFILES_converged.jsonl')
    rows = []
    for s in states:
        if s['converged']:
            continue
        rows.append({k: s[k] for k in ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn',
                                       'is_profile', 'profile')} | {'p_stored': s['params']})
    if not rows:
        overnight.log('PROFILES2: nothing to continue')
        return
    overnight.log(f'STAGE PROFILES2 (continuation): {[r["profile"] for r in rows]}')
    st = overnight.converge('PROFILES2', rows, base_random=300, step=100, tol=0.01,
                            min_passes=2, max_passes=8)
    overnight.finalise('PROFILES2', st)
    overnight.build_tables()
    for fn, s in st.items():
        overnight.log(f'  PROFILES2 {s["profile"]}: converged={s["converged"]} '
                      f'history={" | ".join("%.3f" % h for h in s["history"])}')
    overnight.log('STAGE PROFILES2 done')


if __name__ == '__main__':
    main()
