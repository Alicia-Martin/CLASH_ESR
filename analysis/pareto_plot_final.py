"""Pareto plot (style of pareto_plot_clash.py / the CLASH paper figure) from the FINAL CLASH results:
results_final/final_ranking_all_functions.csv (cluster runs, top 300+ re-run at N=5000) and, optionally,
the converged global/local fits (global_local_fits/final/global_local_final.csv).

ESR curve: at each complexity, the best DL (red) and the best -logL (blue) over the functions of that
complexity. The -logL curve uses verified fits only: re-run functions that pass the checks, the verified
likelihood front of the overnight re-optimisation, and the global/local fits (see rows_final). Every function is counted at the LOWEST complexity where its fit appears (same -logL within
--dup-tol = same fit), so each complexity shows its best new function. Rows used: every row of the table
with a finite DL_final except DUPLICATE (a COVERED row is its re-run function's fit at its own complexity); GRID/REPRO-flagged
rows are left out unless --include-grid. --no-nested-pow drops functions with a pow inside a pow
(build_combined_global_local.nested_pow).
--global-local: the global/local fits are part of the function space at their complexity, so the curves
are the minima over all-local AND global/local fits; the global/local points are also drawn as open
markers.
Standard profiles: the cluster re-run of verify_glamdring/lib_profiles (make_profiles_library.py; same
run_verify_clash.py pipeline as the functions, checked with check_top300.py) when its check_verify_profiles
files are in verify_screen_glamdring/; otherwise the converged profile fits of the overnight re-optimisation (pareto_plot_clash.
profile_values; the same per-cluster data and N=5000 likelihood; they were not re-run on the cluster --
the overnight DLs of the top functions agree with the final ones to 0.5-2.5 nats).

  python pareto_plot_final.py [--global-local] [--no-nested-pow] [--include-grid]
Writes results_final/pareto/pareto_final[...].{pdf,png} and the per-complexity values (.csv).
"""
import argparse
import bisect
import csv
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pareto_plot_clash as P  # noqa: E402
from build_combined_global_local import nested_pow  # noqa: E402

OUT = f'{HERE}/results_final/pareto'


def rows_final(include_grid, no_nested):
    """Rows of the final table. A SAME_NLL row is the same fit as a ranked row: it takes that row's
    status (so the twin of a GRID function is left out with it). Only re-run, checked fits (status OK,
    or GRID/REPRO with --include-grid) enter the -logL curve (nll_ok): the -logL of a function that was
    never re-run is the original run's value, and the lowest of those (38-46 nats, with codelens of
    230-310) are the pole/grid exploits that the re-runs and the verified likelihood front removed."""
    t = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv')
    t = t[np.isfinite(t.DL_final) & (t.status != 'DUPLICATE')]
    st_of_rank = {int(r): s for r, s in zip(t.rank_final, t.status) if r == r}

    def eff_status(s):
        return st_of_rank[int(s.split('#')[1])] if s.startswith('SAME_NLL') else s

    # A COVERED row (not re-run; same ORIGINAL -logL to 2 d.p. as a re-run function, its twin) is used only
    # if the twin's re-run -logL equals the row's original -logL within 0.01: then the re-run confirmed that
    # very fit, and the row is that fit at its own complexity with its own (original) DL, the twin's status.
    # Otherwise the row is left out, as in the ranking.
    twin = {}
    for r in t[t.source != 'original'].itertuples():
        v = (r.DL_final - r.DL_original, r.negloglike, eff_status(r.status))
        for k in (r.function, r.rerun_function):
            if isinstance(k, str) and k:
                twin.setdefault(k, v)
    out = []
    for r in t.itertuples():
        DL, nll, st = r.DL_final, r.negloglike, eff_status(r.status)
        if r.status == 'COVERED':
            if r.rerun_function not in twin:
                continue
            _, tnll, st = twin[r.rerun_function]
            if not abs(tnll - r.negloglike) < 0.01:
                continue
            DL, nll = r.DL_original, tnll
        if st in (() if include_grid else ('GRID', 'REPRO')):
            continue
        out.append(dict(comp=int(r.comp), fn=r.function, DL=float(DL), nll=float(nll), status=st,
                        kind='all-local', gi='', nll_ok=st != 'original', covered=r.status == 'COVERED'))
    return [o for o in out if not (no_nested and nested_pow(o['fn']))]


def rows_lik_front(no_nested):
    """The verified best-likelihood functions of the overnight re-optimisation (likelihood_front.py,
    quadrature-checked, status OK; same per-cluster data and N=5000 likelihood): -logL curve only."""
    import overnight
    p = f'{overnight.OUT}/lik_front_quad.jsonl'
    out = [dict(comp=int(o['comp']), fn=o['fn'], DL=math.inf, nll=float(o['nll_5000']), status='lik-front',
                kind='all-local', gi='', nll_ok=True) for o in overnight.read_jsonl(p) if o['status'] == 'OK']
    return [o for o in out if not (no_nested and nested_pow(o['fn']))]


def rows_gl(no_nested):
    g = pd.read_csv(f'{HERE}/global_local_fits/final/global_local_final.csv')
    out = [dict(comp=int(r.comp), fn=r.function, DL=float(r.DL), nll=float(r.negloglike_fit), status='global/local',
                kind='global/local', gi=r.global_indices, nll_ok=True) for r in g.itertuples()]
    return [o for o in out if not (no_nested and nested_pow(o['fn']))]


def _front(rows, comps, dup_tol, key):
    """{comp: best row by `key`} over the fits of each complexity, each fit counted at the lowest
    complexity where it appears (same function string, or same -logL within dup_tol, within each kind:
    an all-local and a global/local fit are never the same fit). Within a complexity the rows are visited
    by DL, ties (to 0.01) to a ranked row rather than a COVERED copy, so a fit keeps its table spelling."""
    rows = sorted((r for r in rows if r['comp'] in comps),
                  key=lambda r: (r['comp'], round(r['DL'], 2) if math.isfinite(r['DL']) else math.inf,
                                 r.get('covered', False)))
    kept = {'all-local': [], 'global/local': []}
    seen_fn, out = set(), {}
    for r in rows:
        if (r['kind'], r['fn']) in seen_fn:
            continue
        seen_fn.add((r['kind'], r['fn']))
        if math.isfinite(r['nll']):
            k = kept[r['kind']]
            i = bisect.bisect_left(k, r['nll'] - dup_tol)
            if i < len(k) and k[i] <= r['nll'] + dup_tol:
                continue
            bisect.insort(k, r['nll'])
        v = r[key]
        if math.isfinite(v) and (r['comp'] not in out or v < out[r['comp']][key]):
            out[r['comp']] = r
    return out


def per_comp(rows, comps, dup_tol):
    """{comp: {'DL': row, 'nll': row}}: the DL curve over all rows; the -logL curve over the verified
    fits only (nll_ok), de-duplicated among themselves, so an unverified copy never hides a verified fit."""
    d = _front(rows, comps, dup_tol, 'DL')
    n = _front([r for r in rows if r['nll_ok']], comps, dup_tol, 'nll')
    return {c: {'DL': d[c], 'nll': n.get(c)} for c in d if c in n}


def profiles_glamdring():
    """{profile: (comp, DL, -logL, passes)} from the cluster run of lib_profiles (run name verify_profiles,
    checked with check_top300.py), if it has been copied back; {} otherwise."""
    d = f'{HERE}/verify_screen_glamdring'
    if not os.path.exists(f'{d}/check_verify_profiles.csv'):
        return {}
    name = {r['function']: r['profile'] for r in csv.DictReader(open(f'{HERE}/verify_glamdring/lib_profiles/selection.csv'))}
    nll = {}
    for r in csv.DictReader(open(f'{d}/check_verify_profiles_pairs.csv')):
        nll[r['function']] = nll.get(r['function'], 0.0) + float(r['esr_final'])
    return {name[r['function']]: (int(r['comp']), float(r['DL_new']), nll[r['function']], r['passes'] == '1')
            for r in csv.DictReader(open(f'{d}/check_verify_profiles.csv'))}


def figure(best, gl_best, profs, base):
    import matplotlib.pyplot as plt
    comps = sorted(best)
    DL = np.array([best[c]['DL']['DL'] for c in comps])
    nll = np.array([best[c]['nll']['nll'] for c in comps])
    DL0 = min([DL.min()] + [v[1] for v in profs.values()])
    nll0 = min([nll.min()] + [v[2] for v in profs.values()])
    fig, ax1 = plt.subplots(1, 1, figsize=(5.8, 4.4))
    ax2 = ax1.twinx()
    ax1.plot(comps, DL - DL0, marker='o', color=P.DL_COLOR, ms=P.MARKER_MS, lw=P.LINE_W)
    ax2.plot(comps, nll - nll0, marker='o', color=P.LOGL_COLOR, ms=P.MARKER_MS, lw=P.LINE_W)
    if gl_best:   # the global/local fits among the minima: open markers
        for c in comps:
            if best[c]['DL']['kind'] == 'global/local':
                ax1.scatter([c], [best[c]['DL']['DL'] - DL0], s=60, facecolors='none', edgecolors=P.DL_COLOR, zorder=5)
            if best[c]['nll']['kind'] == 'global/local':
                ax2.scatter([c], [best[c]['nll']['nll'] - nll0], s=60, facecolors='none', edgecolors=P.LOGL_COLOR, zorder=5)
    for name, (comp, pDL, pnll) in profs.items():
        m = P.PROFILE_MARKER.get(name, 'o')
        ax1.scatter([comp], [pDL - DL0], marker=m, s=P.PROFILE_S, color=P.DL_COLOR, zorder=4)
        ax2.scatter([comp], [pnll - nll0], marker=m, s=P.PROFILE_S, color=P.LOGL_COLOR, zorder=4)
    ax1.set_xlabel('Complexity')
    ax1.set_ylabel(r'$\Delta L \left( D \right)$', color=P.DL_COLOR)
    ax2.set_ylabel(r'$-\Delta \log \mathcal{L}$', color=P.LOGL_COLOR)
    ax1.tick_params(axis='y', colors=P.DL_COLOR)
    ax2.tick_params(axis='y', colors=P.LOGL_COLOR)
    ax2.spines['left'].set_color(P.DL_COLOR)
    ax2.spines['right'].set_color(P.LOGL_COLOR)
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    xs = comps + [v[0] for v in profs.values()]
    ax1.set_xticks(range(min(xs), max(xs) + 1))
    h = [plt.Line2D([], [], color='black', lw=0, marker=P.PROFILE_MARKER.get(n, 'o'), ms=P.LEGEND_MS, label=n)
         for n in profs]
    if gl_best:
        h.append(plt.Line2D([], [], color='black', lw=0, marker='o', mfc='none', ms=7, label='global/local'))
    ax1.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=6 if gl_best else 5, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{base}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return DL0, nll0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comps', default='5,6,7,8,9,10')
    ap.add_argument('--profiles', default=P.PAPER_PROFILES)
    ap.add_argument('--global-local', action='store_true')
    ap.add_argument('--no-nested-pow', action='store_true')
    ap.add_argument('--include-grid', action='store_true')
    ap.add_argument('--dup-tol', type=float, default=0.005,
                    help='same fit = same -logL within this (the 2 d.p. rule; 0.05 merges unrelated fits among 85k rows)')
    a = ap.parse_args()
    comps = [int(c) for c in a.comps.split(',')]
    rows = rows_final(a.include_grid, a.no_nested_pow) + rows_lik_front(a.no_nested_pow)
    if a.global_local:
        rows += rows_gl(a.no_nested_pow)
    best = per_comp(rows, comps, a.dup_tol)
    names = [n.strip() for n in a.profiles.split(',')]
    pv = P.profile_values(names)                 # overnight converged fits
    for n, (c, d, l, ok) in profiles_glamdring().items():   # the cluster re-run, when available
        print(f'  {n}: cluster re-run (passes checks: {ok}) replaces the overnight value '
              f'(DL {pv[n][1]:.2f} -> {d:.2f}, -logL {pv[n][2]:.2f} -> {l:.2f})' if n in pv else f'  {n}: cluster re-run')
        pv[n] = (c, d, l)
    profs = {n: pv[n] for n in names if n in pv and min(comps) <= pv[n][0] <= max(comps)}
    os.makedirs(OUT, exist_ok=True)
    base = f'{OUT}/pareto_final' + ('_global_local' if a.global_local else '') + \
        ('_no_nested_pow' if a.no_nested_pow else '') + ('_with_grid' if a.include_grid else '')
    DL0, nll0 = figure(best, a.global_local, profs, base)
    with open(f'{base}.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['comp', 'what', 'value', 'delta', 'kind', 'global_indices', 'status', 'function'])
        for c in sorted(best):
            for what, key, ref in (('DL', 'DL', DL0), ('-logL', 'nll', nll0)):
                r = best[c][key]
                w.writerow([c, what, f"{r[key]:.3f}", f"{r[key] - ref:.3f}", r['kind'], r['gi'], r['status'], r['fn']])
        for n, (c, d, l) in profs.items():
            w.writerow([c, f'profile {n}', f'{d:.3f}', f'{d - DL0:.3f}', 'profile', '', '', f'-logL {l:.3f}'])
    print(f'== {os.path.basename(base)}')
    for c in sorted(best):
        d, l = best[c]['DL'], best[c]['nll']
        print(f"  comp {c:2d}: DL {d['DL']:8.2f} ({d['DL'] - DL0:6.2f}) {d['kind']:12s} {d['gi']:9s} {d['status']:8s} {d['fn']}")
        print(f"           -logL {l['nll']:8.2f} ({l['nll'] - nll0:6.2f}) {l['kind']:12s} {l['gi']:9s} {l['status']:8s} {l['fn']}")
    for n, (c, d, l) in profs.items():
        print(f'  {n:10s} comp {c:2d}: DL {d:8.2f} ({d - DL0:6.2f})  -logL {l:8.2f} ({l - nll0:6.2f})')
    print(f'  -> {base}.pdf/.png/.csv')


if __name__ == '__main__':
    main()
