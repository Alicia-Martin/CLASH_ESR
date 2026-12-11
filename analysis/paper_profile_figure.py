"""Paper figure: ESD, density and enclosed mass of the three best ESR functions and NFW for
representative CLASH clusters (rows), with 16-84 per cent posterior bands.

Posterior samples: those of the final mass runs (the same chains the M200 values come from):
  ESR : results_final/masses/esr/mcmc_results_cluster_<c>.npz  (sampled_params per function)
  NFW : results_sqrt_grid/reoptimised/masses/nfw_individual/nfw_results_<c>.npz (mcmc_samples_all)
ESD from the sqrt-grid integrator at N=5000 (esd_fixed, as every final fit). rho in 1e12 Msun/Mpc^3 (the
units of the fits), so M(<r) is in 1e12 Msun; plotted in Msun. The dotted grey line in the mass panel is
M = (4/3) pi r^3 200 rho_crit(z): its crossing with M(<r) is (r200, M200). Grey shading: observed radial range.
Style follows the HSC paper's posterior figure (martin2026).

  python paper_profile_figure.py [--clusters a2261,macsj0717,a383] [--n 300]
Writes results_final/paper_tables/profiles_<clusters>.{pdf,png}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy.integrate import cumulative_trapezoid  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import esd_fixed  # noqa: E402

DATA = f'{HERE}/../data/CLASH_fixed_cosmo'
ESR_DIR = f'{HERE}/results_final/masses/esr'
NFW_DIR = f'{HERE}/results_sqrt_grid/reoptimised/masses/nfw_individual'
OUT = f'{HERE}/results_final/paper_tables'
NFW = 'a0/(pow(Abs(a1) + x,2)*x)'
FUNCS = [  # string as in the mass run, label, colour (as the HSC paper: matplotlib tab10, NFW purple)
    ('(a0 + pow(Abs(a1),x)/a2)/x', r'$(\theta_0+|\theta_1|^{r}/\theta_2)/r$', 'C0', '-'),
    ('a0/(x*(x + pow(Abs(a1),x)))', r'$\theta_0/[r(r+|\theta_1|^{r})]$', 'C1', '-'),
    ('a0/(x**2 + pow(Abs(a1),x))', r'$\theta_0/(r^2+|\theta_1|^{r})$', 'C2', '-'),
    (NFW, 'NFW', 'C4', '-'),
]
NAMES = {'a2261': 'A2261', 'macsj0717': 'MACSJ0717', 'a383': 'A383', 'rxj2129': 'RXJ2129',
         'macsj1931': 'MACSJ1931', 'macsj0416': 'MACSJ0416'}


def rho_crit(z):
    """Msun/Mpc^3, flat LCDM H0=70, Om=0.27 (as the mass runs)."""
    G, Mpc, Msun = 6.674e-11, 3.086e22, 1.989e30
    H = 70e3 / Mpc * np.sqrt(0.27 * (1 + z) ** 3 + 0.73)
    return 3 * H ** 2 / (8 * np.pi * G) * Mpc ** 3 / Msun


def lam(f):
    x = sp.Symbol('x')
    a = sp.symbols('a0:4')
    e = sp.sympify(f, locals={'Abs': sp.Abs, 'pow': sp.Pow, 'x': x, **{f'a{i}': a[i] for i in range(4)}})
    k = 1 + max([int(str(s)[1]) for s in e.free_symbols if str(s).startswith('a')], default=-1)
    return sp.lambdify((x,) + a[:k], e, 'numpy'), k


def samples(c, f, n, rng):
    if f == NFW:
        S = np.asarray(np.load(f'{NFW_DIR}/nfw_results_{c}.npz', allow_pickle=True)['mcmc_samples_all'], float)
    else:
        S = None
        for e in np.load(f'{ESR_DIR}/mcmc_results_cluster_{c}.npz', allow_pickle=True)['mcmc_results']:
            if e['func'] == f and e.get('sampled_params') is not None and len(e['sampled_params']):
                S = np.asarray(e['sampled_params'], float)
        if S is None:
            raise SystemExit(f'no samples for {f} in {c}')
    return S[rng.choice(len(S), size=min(n, len(S)), replace=False)]


def bands(fn, S, r_esd, r_rho):
    esd, rho, mass = [], [], []
    for p in S:
        with np.errstate(all='ignore'):
            y = np.asarray(fn(r_rho, *p), float) * np.ones_like(r_rho)
            e = np.asarray(esd_fixed.ExcessSurfaceDensity.calculate(r_esd, fn, params=tuple(p), num_points=5000), float)
        y = np.where(np.isfinite(y) & (y > 0), y, np.nan)
        m = cumulative_trapezoid(4 * np.pi * r_rho ** 2 * np.nan_to_num(y), r_rho, initial=0.0)
        esd.append(np.where(np.isfinite(e), e, np.nan))
        rho.append(y)
        mass.append(m)
    q = lambda A: np.nanpercentile(np.asarray(A), [16, 50, 84], axis=0)  # noqa: E731
    return q(esd), q(rho), q(mass)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clusters', default='a2261,macsj0717,a383')
    ap.add_argument('--n', type=int, default=300)
    a = ap.parse_args()
    cl = a.clusters.split(',')
    rng = np.random.default_rng(1)
    plt.rcParams.update({'font.size': 19, 'axes.labelsize': 22, 'legend.fontsize': 18,
                         'xtick.labelsize': 18, 'ytick.labelsize': 18})
    fig, axes = plt.subplots(len(cl), 3, figsize=(17, 5.0 * len(cl)), squeeze=False, sharex='col')
    r_rho = np.geomspace(1e-4, 10, 600)
    for row, c in enumerate(cl):
        d = pd.read_csv(f'{DATA}/{c}_ESD.csv')
        R, y, dy = d.R_mpc.values, d.ESD.values, d.err_ESD.values
        z = float(np.load(f'{NFW_DIR}/nfw_results_{c}.npz', allow_pickle=True)['redshift'])
        r_esd = np.geomspace(0.15, 10, 120)
        ax_e, ax_r, ax_m = axes[row]
        for f, lab, col, ls in FUNCS:
            fn, k = lam(f)
            S = samples(c, f, a.n, rng)[:, :k]
            (e_lo, e_md, e_hi), (r_lo, r_md, r_hi), (m_lo, m_md, m_hi) = bands(fn, S, r_esd, r_rho)
            for ax, xx, lo, md, hi in ((ax_e, r_esd, e_lo, e_md, e_hi), (ax_r, r_rho, r_lo, r_md, r_hi),
                                       (ax_m, r_rho, m_lo, m_md, m_hi)):
                ax.fill_between(xx, lo, hi, color=col, alpha=0.3, lw=0)
                ax.plot(xx, md, color=col, ls=ls, lw=2, label=lab if (row == 0 and ax is ax_r) else None)
        ax_e.errorbar(R, y, dy, fmt='o', ms=5, color='k', ecolor='k', elinewidth=2, capsize=3, zorder=5,
                      label=NAMES.get(c, c))
        ax_e.axhline(0, color='k', ls='--', lw=1)
        ax_e.legend(loc='upper right', handlelength=0.8)
        for ax in (ax_r, ax_m):
            ax.axvspan(R.min(), R.max(), color='0.9', zorder=0, lw=0)
        ax_m.plot(r_rho, 4 / 3 * np.pi * r_rho ** 3 * 200 * rho_crit(z) / 1e12, color='0.4', ls=':', lw=2,
                  label=r'$200\,\rho_\mathrm{crit}$')
        ax_e.set_xscale('log')
        ax_e.set_xlim(0.15, 10)
        ax_e.set_ylabel(r'$\Delta\Sigma\ [10^{12}\,\mathrm{M_\odot/Mpc^2}]$')
        ax_r.set(xscale='log', yscale='log', xlim=(0.01, 10), ylim=(1e-1, 1e5))
        ax_r.set_ylabel(r'$\rho\ [10^{12}\,\mathrm{M_\odot/Mpc^3}]$')
        ax_m.set(xscale='log', yscale='log', xlim=(0.01, 10), ylim=(1, 3e4))
        ax_m.set_ylabel(r'$M(<r)\ [10^{12}\,\mathrm{M_\odot}]$')
    axes[-1, 0].set_xlabel(r'$R$ [Mpc]', fontsize=24)
    axes[-1, 1].set_xlabel(r'$r$ [Mpc]', fontsize=24)
    axes[-1, 2].set_xlabel(r'$r$ [Mpc]', fontsize=24)
    # one legend on top: the functions, NFW, 200 rho_crit and the observed radial range
    from matplotlib.lines import Line2D
    h, l = axes[0, 1].get_legend_handles_labels()
    from matplotlib.patches import Patch
    h += [Line2D([], [], color='0.4', ls=':', lw=2), Patch(facecolor='0.9', edgecolor='none')]
    l += [r'$\frac{4}{3}\pi r^3\,200\,\rho_\mathrm{crit}$', 'observed range']
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.0, columnspacing=1.2, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.935), h_pad=0.6, w_pad=1.2)
    os.makedirs(OUT, exist_ok=True)
    base = f'{OUT}/profiles_{"_".join(cl)}'
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=200)
    print('->', base + '.pdf/.png')


if __name__ == '__main__':
    main()
