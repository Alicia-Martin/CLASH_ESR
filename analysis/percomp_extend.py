"""Extend the per-complexity re-optimisation to the top-N (by reported DL) of the given
complexities, so that the Pareto plot's best NEW function per complexity (after removing
re-appearances of lower-complexity fits, pareto_plot_clash.py) is drawn from re-optimised
functions. Same treatment as overnight.py (converge -> codelen -> quadrature).
Usage: python percomp_extend.py --comps 5,6,7,8 --top 30 [--workers 2]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import reopt_top  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comps', default='5,6,7,8')
    ap.add_argument('--top', type=int, default=30)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    overnight.WORKERS = a.workers
    done = set(overnight.all_final())
    for comp in [int(c) for c in a.comps.split(',')]:
        rows = [dict(r) for r in reopt_top.build_pool([comp], top=None)[:a.top] if r['fn'] not in done]
        if not rows:
            continue
        tag = f'C{comp}_top{a.top}'
        overnight.log(f'STAGE {tag}: {len(rows)} functions')
        st = overnight.converge(tag, overnight.with_stored(rows))
        overnight.finalise(tag, st)
        done |= {r['fn'] for r in rows}
    overnight.build_tables()
    overnight.log('percomp_extend done')


if __name__ == '__main__':   # guard: spawned workers re-import this module
    main()
