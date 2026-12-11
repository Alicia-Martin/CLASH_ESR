#!/usr/bin/env python3
"""Fitted profile shapes of the functions that do well on both CLASH and HSC, plus CLASH #1.

For each function: r^2 rho(r), normalised to 1 at r = R_NORM (1 Mpc, inside both data ranges), for every CLASH
cluster (top row, per-cluster fit) and every HSC stack (bottom row), with the median curve. r^2 rho is flat for
rho ~ r^-2 (isothermal), rises for a shallower and falls for a steeper profile, so the panels show directly
where each fit is isothermal, cusped or truncated. Shaded: the radial range of the data
(CLASH 0.2-6.1 Mpc from esr/data/all_clash_esd.txt; HSC 0.57-4.4 Mpc, rp of the XXL stacks).
Profiles with rho(R_NORM) <= 0 or non-finite (negative fitted amplitude in a few noisy HSC stacks, and the
rho = 0 zero-signal fits) cannot be normalised and are left out; their number is printed on each panel.

Params: CLASH from the re-run codelen_matches files (cols 3-6, the library row of verify_top300), HSC from
HSC-CLASH/output_bestCLASH_final_rho0/output_WL_<stack>/codelen_matches_comp<N>.dat (best variant per stack).
Output: results_final/paper_tables/profile_shapes_clash_hsc.{pdf,png}
"""
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import global_local_final as G  # noqa: E402
import rerun_nll_from_files as RN  # noqa: E402

HSC_DIR = os.path.join(HERE, '..', 'HSC-CLASH', 'output_bestCLASH_final_rho0')
HSC_LIB = os.path.join(HERE, 'results_final', 'best100_hsc_sparc_library')
OUT = os.path.join(HERE, 'results_final', 'paper_tables', 'profile_shapes_clash_hsc')
R_NORM = 1.0
R = np.logspace(np.log10(0.1), np.log10(8.0), 300)
CLASH_RANGE, HSC_RANGE = (0.2, 6.1), (0.57, 4.4)

# (function, comp, label); CLASH / HSC / joint ranks from clash_hsc_comparison.csv
FUNCS = [('a0/(x**2 + pow(Abs(a1),x))', 9, 'CLASH #3, HSC #2, joint #1'),
         ('a0/(x*(x + pow(Abs(a1),x)))', 9, 'CLASH #2, HSC #8, joint #3'),
         ('(a0/x + a1)/x', 7, 'CLASH #23, HSC #1, joint #2'),
         ('(a0 + pow(Abs(a1),x)/a2)/x', 9, 'CLASH #1, HSC #67')]
LIBSTR = {'(a0 + pow(Abs(a1),x)/a2)/x': '(a1*pow(Abs(a0),x) + a2)/x'}   # library spelling of #1 (CLASH and HSC)
NS = {'pow': np.power, 'Abs': np.abs, 'exp': np.exp, 'log': np.log}
TEX = {'a0/(x**2 + pow(Abs(a1),x))': r'$a_0/(x^2+|a_1|^x)$',
       'a0/(x*(x + pow(Abs(a1),x)))': r'$a_0/[x(x+|a_1|^x)]$',
       '(a0/x + a1)/x': r'$(a_0/x+a_1)/x$',
       '(a0 + pow(Abs(a1),x)/a2)/x': r'$(a_0+|a_1|^x/a_2)/x$'}


def rho(fn, p, x):
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        return eval(fn, dict(NS, x=x, a0=p[0], a1=p[1], a2=p[2], a3=p[3])) * np.ones_like(x)


def shape(fn, p):
    r0 = rho(fn, p, np.array([R_NORM]))[0]
    if not (np.isfinite(r0) and r0 > 0):
        return None
    y = R ** 2 * rho(fn, p, R) / (R_NORM ** 2 * r0)
    return y if np.all(np.isfinite(y)) else None


def clash_params(fn, comp):
    lib = f'{G.HERE}/verify_glamdring/{G.RUN_LIB["verify_top300"]}/compl_{comp}/all_equations_{comp}.txt'
    s = LIBSTR.get(fn, fn)
    row = G.first_row(lib)[s]
    return s, [G.read_rows(f'{RN.outdir("verify_top300", n)}/codelen_matches_comp{comp}.dat', {row})[row][3:7]
               for n in G.NAMES]


def hsc_params(fn, comp):
    uniq = open(f'{HSC_LIB}/compl_{comp}/unique_equations_{comp}.txt').read().splitlines()
    i = uniq.index(LIBSTR.get(fn, fn))
    out = []
    for d in sorted(x for x in os.listdir(HSC_DIR) if x.startswith('output_WL_')):
        m = np.atleast_2d(np.genfromtxt(f'{HSC_DIR}/{d}/codelen_matches_comp{comp}.dat'))
        rows = np.where(m[:, 2].astype(int) == i)[0]
        dl = m[rows, 0] + m[rows, 1]
        ok = np.isfinite(dl)
        if ok.any():
            out.append(m[rows[ok][np.argmin(dl[ok])], 3:7])
    return out


def panel(ax, fn, plist, colour, rng):
    """Individual fits only (no median/band: the fits are a mixture of shapes). Counted separately:
    zero model (rho = 0: all params snapped to 0, no detectable signal), rho(1 Mpc) < 0 (negative amplitude),
    and exactly isothermal fits (rho = a0/x^2 after snapping), drawn as one thick line at 1."""
    n_zero = n_neg = n_iso = 0
    ys = []
    for p in plist:
        r0 = rho(fn, p, np.array([R_NORM]))[0]
        if r0 == 0 or np.all(np.asarray(p) == 0):
            n_zero += 1
            continue
        if np.isfinite(r0) and r0 < 0:
            n_neg += 1
            continue
        y = shape(fn, p)
        if y is None:
            continue
        if np.max(np.abs(np.log(y))) < 1e-6:
            n_iso += 1
        else:
            ys.append(y)
    ax.axvspan(*rng, color='0.93', zorder=0)
    for y in ys:
        ax.plot(R, y, color=colour, lw=0.7, alpha=0.3 if len(ys) > 40 else 0.6, zorder=1)
    if n_iso:
        ax.axhline(1, color=colour, lw=2.2, zorder=2)
    else:
        ax.axhline(1, color='0.5', lw=0.6, ls=':', zorder=1)
    txt = [f'{len(ys)} curved']
    if n_iso:
        txt.append(rf'{n_iso} pure $r^{{-2}}$ (thick)')
    if n_zero:
        txt.append(f'{n_zero} zero model')
    if n_neg:
        txt.append(r'%d with $\rho(1\,$Mpc$)<0$' % n_neg)
    ax.text(0.04, 0.04, '\n'.join(txt) + f'  (of {len(plist)})', transform=ax.transAxes, fontsize=7,
            color='0.25', va='bottom', zorder=5, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
    return dict(curved=len(ys), iso=n_iso, zero=n_zero, neg=n_neg)


def main():
    fig, axes = plt.subplots(2, len(FUNCS), figsize=(3.0 * len(FUNCS), 5.4), sharex=True, sharey='row')
    for j, (fn, comp, lab) in enumerate(FUNCS):
        s, pc = clash_params(fn, comp)
        fit_fn = s                                   # CLASH params belong to the library spelling
        ph = hsc_params(fn, comp)
        nc = panel(axes[0, j], fit_fn, pc, 'C0', CLASH_RANGE)
        nh = panel(axes[1, j], LIBSTR.get(fn, fn), ph, 'C3', HSC_RANGE)
        axes[0, j].set_title(TEX[fn] + '\n' + lab, fontsize=9)
        print(f'{fn}: CLASH {nc}/{len(pc)}, HSC {nh}/{len(ph)} profiles shown')
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(R[0], R[-1])
    axes[0, 0].set_ylim(1e-2, 1e2)
    axes[1, 0].set_ylim(1e-2, 1e2)
    axes[0, 0].set_ylabel('CLASH\n' + r'$r^2\rho(r)\,/\,[r^2\rho]_{1\,\mathrm{Mpc}}$')
    axes[1, 0].set_ylabel('HSC\n' + r'$r^2\rho(r)\,/\,[r^2\rho]_{1\,\mathrm{Mpc}}$')
    for ax in axes[1]:
        ax.set_xlabel(r'$r$ [Mpc]')
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}.{ext}', dpi=200)
    print(f'-> {OUT}.pdf/.png')


if __name__ == '__main__':
    main()
