"""Pareto plot in the style of the paper figure (ESR_CLASH/final_funcs/pareto_CLASH.png),
from the re-optimised overnight results.

Left axis (red):   Delta L(D)   = best DL at each complexity - min over complexities
Right axis (blue): -Delta logL  = best (lowest) -logL at each complexity - min over complexities
Both curves are minima over EVERYTHING evaluated at that complexity: the re-optimised ESR
functions (quadrature-confirmed), the verified best-likelihood functions from
likelihood_front.py, and the standard profile(s) of that complexity -- a profile is part of
the function space at its complexity, so it can never lie below its curve. The likelihood
uses each function's best UNPINNED fit (pinning params to 0 trades -logL for codelen in
the DL; it is not the best likelihood). Profiles: own marker, plotted in both colours.

Usage:  python plot_pareto_paper_style.py [--out FILE] [--comps 5-10]
"""
import argparse
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight  # noqa: E402
import reopt_top  # noqa: E402

RED, BLUE = '#e41a1c', '#377eb8'
PROFILE_MARKERS = {'gNFW': 'x', 'NFW': '+', 'Isothermal': 's', 'pISO': 'D', 'Einasto': 'o',
                   'Burkert': 'v', 'DZ': '^', 'DC14': '*'}
PROFILE_ORDER = ['gNFW', 'Isothermal', 'pISO', 'Einasto', 'NFW', 'Burkert', 'DZ', 'DC14']  # paper legend order


def best_unpinned_nll(profiles):
    """fn -> lowest total -logL@5000 over every converge state (unpinned best fit)."""
    best = {}
    for p in glob.glob(f'{overnight.OUT}/*_converged.jsonl'):
        for s in overnight.read_jsonl(p):
            if bool(s.get('is_profile')) != profiles:
                continue
            t = sum(s['nll_fine_clusters'])
            if t == t and (s['fn'] not in best or t < best[s['fn']]):
                best[s['fn']] = t
    return best


def curves(lo, hi):
    finals = overnight.all_final()
    profs = overnight.all_final(profiles=True)
    nll_fn = best_unpinned_nll(False)
    nll_pr = best_unpinned_nll(True)
    lik = [json.loads(l) for l in open(f'{overnight.OUT}/lik_front_quad.jsonl')] \
        if os.path.exists(f'{overnight.OUT}/lik_front_quad.jsonl') else []
    dl_c, nll_c, src = {}, {}, {}
    for comp in range(lo, hi + 1):
        dls, nlls = [], []
        for r in reopt_top.build_pool([comp], top=None):
            rec = finals.get(r['fn'])
            if rec is None or rec['status'] != 'OK':
                continue
            if math.isfinite(rec['DL_rank']):
                dls.append((rec['DL_rank'] - rec['ayfeyn'] + r['ayfeyn'], r['fn']))
            if r['fn'] in nll_fn:
                nlls.append((nll_fn[r['fn']], r['fn']))
        nlls += [(o['nll_5000'], o['fn']) for o in lik if o['comp'] == comp and o['status'] == 'OK']
        for p in profs.values():
            if int(p['comp']) == comp and p['status'] == 'OK':
                dls.append((p['DL_rank'], p['profile']))
                nlls.append((nll_pr.get(p['fn'], p['nll_final']), p['profile']))
        if dls:
            dl_c[comp] = min(dls)
        if nlls:
            nll_c[comp] = min(nlls)
    return dl_c, nll_c, profs, nll_pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(overnight.TABLES, 'pareto_CLASH_reopt.png'))
    ap.add_argument('--comps', default='5-10')
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.comps.split('-'))
    dl_c, nll_c, profs, nll_pr = curves(lo, hi)
    comps = sorted(set(dl_c) & set(nll_c))
    dl0 = min(dl_c[c][0] for c in comps)
    nll0 = min(nll_c[c][0] for c in comps)

    fig, ax1 = plt.subplots(figsize=(5.8, 4.4), dpi=300)
    ax2 = ax1.twinx()
    ax1.plot(comps, [dl_c[c][0] - dl0 for c in comps], '-o', color=RED, lw=2, ms=6, zorder=3)
    ax2.plot(comps, [nll_c[c][0] - nll0 for c in comps], '-o', color=BLUE, lw=2, ms=6, zorder=3)
    prof = sorted([p for p in profs.values() if lo <= int(p['comp']) <= hi and p['status'] == 'OK'],
                  key=lambda p: PROFILE_ORDER.index(p['profile']) if p['profile'] in PROFILE_ORDER else 99)
    handles = []
    for p in prof:
        m = PROFILE_MARKERS.get(p['profile'], 'o')
        c = int(p['comp'])
        size = 90 if m in ('x', '+') else 70
        ax1.scatter([c], [p['DL_rank'] - dl0], marker=m, color=RED, s=size, zorder=4, linewidths=2.5)
        ax2.scatter([c], [nll_pr.get(p['fn'], p['nll_final']) - nll0], marker=m, color=BLUE, s=size,
                    zorder=4, linewidths=2.5)
        handles.append(Line2D([], [], marker=m, color='k', ls='', ms=7, mew=2.5, label=p['profile']))

    ax1.set_xlabel('Complexity')
    ax1.set_ylabel(r'$\Delta L(D)$', color=RED)
    ax2.set_ylabel(r'$-\Delta \log \mathcal{L}$', color=BLUE)
    ax1.tick_params(axis='y', colors=RED)
    ax2.tick_params(axis='y', colors=BLUE)
    ax2.spines['right'].set_color(BLUE)
    ax1.set_xticks(range(lo, hi + 1))
    ax1.set_ylim(0, None)
    ax2.set_ylim(0, None)
    # matplotlib fills legend columns first; reorder so it reads row by row like the paper
    ncol = 4
    rows = -(-len(handles) // ncol)
    grid = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    handles = [grid[r][c] for c in range(ncol) for r in range(rows) if c < len(grid[r])]
    ax1.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=ncol, frameon=False,
               handletextpad=2.0, columnspacing=2.5)
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches='tight')
    import shutil
    shutil.copy(a.out, os.path.join(overnight.MIRROR, os.path.basename(a.out)))
    print(f'min DL {dl0:.2f}   min -logL {nll0:.2f}   -> {a.out}')
    for c in comps:
        print(f'  comp {c:2d}  dDL={dl_c[c][0] - dl0:6.2f} ({dl_c[c][1]})   '
              f'-dlogL={nll_c[c][0] - nll0:7.2f} ({nll_c[c][1]})')
    for p in prof:
        print(f"  {p['profile']:10s} comp {p['comp']:>2}  dDL={p['DL_rank'] - dl0:6.2f}  "
              f"-dlogL={nll_pr.get(p['fn'], p['nll_final']) - nll0:7.2f}")


if __name__ == '__main__':
    main()
