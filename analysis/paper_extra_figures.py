"""Extra CLASH paper figures (not yet in the draft), written to paper/figures/:

  per_cluster_vs_nfw  (a) per-cluster -logL and -logL+codelen of the best ESR function minus NFW, clusters
                      ordered by SNR; (b) leave-one-cluster-out: Delta L(D)(best - NFW) and whether rank 1
                      stays first among the distinct, re-run functions of the final ranking
  slope_profiles      d ln rho / d ln r of ranks 1-3 and NFW against r/r200, one line per cluster over its
                      observed range (best fits), colour = SNR; thick line = median over clusters
  truncation_scale    rank-2 truncation radius r_t = 1/ln|theta1| against the NFW scale radius and r200
                      (posterior 16-84 per cent); clusters where rank 2 is isothermal shown separately
  data_overview       Delta Sigma of three clusters (low / middle / high SNR) and the SNR distribution
  masses_vs_umetsu2014  ESR and U14-style NFW M200 against the published Umetsu et al. (2014) M200c

Inputs: results_final/paper_tables/ranking_no_grid_no_nested_pow.csv (final distinct ranking), the re-run
ESR output files (per-cluster -logL = col 0, codelen = col 1 of codelen_matches_compN.dat), the mass-run
posteriors (results_final/masses/esr), the NFW fits (results_final/masses/inputs/nfw_converged_params.csv,
results_sqrt_grid/reoptimised/masses/nfw_individual, nfw_Mc_individual) and results_final/masses/final_plots/
mass_table.csv (SNR, NFW(M200,c200) full-range masses for r200).

  python paper_extra_figures.py [--only per_cluster_vs_nfw,slope_profiles,...]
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import global_local_final as G  # noqa: E402
import rerun_nll_from_files as RN  # noqa: E402

OUT = f'{HERE}/paper/figures'
DATA = f'{HERE}/../data/CLASH_fixed_cosmo'
ESR_DIR = f'{HERE}/results_final/masses/esr'
NFW_DIR = f'{HERE}/results_sqrt_grid/reoptimised/masses/nfw_individual'
NAMES = G.NAMES
PRETTY = {'a209': 'A209', 'a2261': 'A2261', 'a383': 'A383', 'a611': 'A611', 'ms2137': 'MS2137'}
pretty = lambda c: PRETTY.get(c, c.upper().replace('MACSJ', 'MACSJ').replace('RXJ', 'RXJ'))  # noqa: E731
FUNCS = [('(a0 + pow(Abs(a1),x)/a2)/x', r'1: $(\theta_0+|\theta_1|^{r}/\theta_2)/r$'),
         ('a0/(x*(x + pow(Abs(a1),x)))', r'2: $\theta_0/[r(r+|\theta_1|^{r})]$'),
         ('a0/(x**2 + pow(Abs(a1),x))', r'3: $\theta_0/(r^2+|\theta_1|^{r})$'),
         ('a0/(pow(Abs(a1) + x,2)*x)', 'NFW')]


def style():
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 18, 'legend.fontsize': 13,
                         'xtick.labelsize': 14, 'ytick.labelsize': 14})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('->', f'{OUT}/{name}.pdf/.png')


def rho_crit(z):
    G_, Mpc, Msun = 6.674e-11, 3.086e22, 1.989e30
    H = 70e3 / Mpc * np.sqrt(0.27 * (1 + z) ** 3 + 0.73)
    return 3 * H ** 2 / (8 * np.pi * G_) * Mpc ** 3 / Msun


def lam(f):
    x = sp.Symbol('x')
    a = sp.symbols('a0:4')
    e = sp.sympify(f, locals={'Abs': sp.Abs, 'pow': sp.Pow, 'x': x, **{f'a{i}': a[i] for i in range(4)}})
    k = 1 + max([int(str(s)[1]) for s in e.free_symbols if str(s).startswith('a')], default=-1)
    return sp.lambdify((x,) + a[:k], e, 'numpy'), k


def cluster_info():
    t = pd.read_csv(f'{HERE}/results_final/masses/final_plots/mass_table.csv').set_index('cluster')
    z = {c: float(np.load(f'{NFW_DIR}/nfw_results_{c}.npz', allow_pickle=True)['redshift']) for c in NAMES}
    r200 = {c: (3 * t.loc[c, 'NFW_Mc_full'] / (4 * np.pi * 200 * rho_crit(z[c]))) ** (1 / 3) for c in NAMES}
    snr = t.SNR.to_dict()
    return snr, z, r200


def nfw_params():
    n = pd.read_csv(f'{HERE}/results_final/masses/inputs/nfw_converged_params.csv').set_index('cluster')
    return n


# ---------------------------------------------------------------- 1
def per_cluster_vectors(rows):
    """{index: (nll[20], codelen[20])} for re-run rows (cols 0 and 1 of codelen_matches_compN.dat)."""
    cache, need, loc = {}, {}, {}
    for x in rows.itertuples():
        if x.source == 'original':
            continue
        c = int(x.comp)
        key = (x.source, c)
        if key not in cache:
            cache[key] = G.first_row(f'{G.HERE}/verify_glamdring/{G.RUN_LIB[x.source]}/compl_{c}/all_equations_{c}.txt')
        hit = [cache[key][s] for s in (x.rerun_function, x.rerun_library_string) if isinstance(s, str) and s in cache[key]]
        if hit:
            need.setdefault(key, set()).add(hit[0])
            loc[x.Index] = (key, hit[0])
    vec = {}
    for key, rws in need.items():
        for j, n in enumerate(NAMES):
            got = G.read_rows(f'{RN.outdir(key[0], n)}/codelen_matches_comp{key[1]}.dat', rws)
            for r in rws:
                v = vec.setdefault((key, r), np.zeros((2, len(NAMES))))
                v[0, j], v[1, j] = got[r][0], got[r][1]
    return {i: vec[k] for i, k in loc.items()}


def nfw_codelen_per_cluster(n):
    """codelen_lite convention: per non-zero parameter log2 + log(|p|/min(Delta,|p|))."""
    out = []
    for c in NAMES:
        s = 0.0
        for p, d in ((n.loc[c, 'a0'], n.loc[c, 'd0']), (n.loc[c, 'a1'], n.loc[c, 'd1'])):
            if p != 0:
                s += np.log(2) + np.log(abs(p) / min(d, abs(p)) if d > 0 else 1.0)
        out.append(s)
    return np.array(out)


def fig_per_cluster(snr):
    rk = pd.read_csv(f'{HERE}/results_final/paper_tables/ranking_no_grid_no_nested_pow.csv')
    ft = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv', dtype={'rank_original': 'object'})
    ft = ft[ft.rank_final.notna()].drop_duplicates(['function', 'comp'])
    rows = rk[rk.repeats_checked].merge(ft[['function', 'comp', 'source', 'rerun_function', 'rerun_library_string']],
                                         on=['function', 'comp', 'source'], how='left')
    V = per_cluster_vectors(rows)
    best = V[0]
    n = nfw_params()
    nfw_nll = n.loc[NAMES, 'negloglike'].values
    nfw_cl = nfw_codelen_per_cluster(n)
    print(f'  NFW codelen from params: {nfw_cl.sum():.2f} (table 56.24); -logL {nfw_nll.sum():.2f} (table 91.05)')
    d_nll = best[0] - nfw_nll
    d_tot = (best[0] + best[1]) - (nfw_nll + nfw_cl)
    order = sorted(range(len(NAMES)), key=lambda j: snr[NAMES[j]])
    # leave-one-out
    dl = {i: rows.loc[i, 'DL_final'] for i in V}
    nfw_DL = 162.47
    loo = []
    for j in range(len(NAMES)):
        dlj = {i: dl[i] - V[i][0, j] - V[i][1, j] for i in V}
        win = min(dlj, key=dlj.get)
        loo.append((dlj[0] - (nfw_DL - nfw_nll[j] - nfw_cl[j]), win, rows.loc[win, 'function']))
    winners = {}
    for j, (_, w, f) in enumerate(loo):
        winners.setdefault(f, []).append(NAMES[j])
    print('  leave-one-out winners:', {f: len(v) for f, v in winners.items()})
    print('  leave-one-out Delta L(D) best-NFW: %.1f to %.1f' % (min(x[0] for x in loo), max(x[0] for x in loo)))

    style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={'width_ratios': [1.35, 1]})
    xs = np.arange(len(order))
    a1.bar(xs - 0.2, d_nll[order], 0.4, color='C0', label=r'$\Delta(-\log\mathcal{L})$')
    a1.bar(xs + 0.2, d_tot[order], 0.4, color='C1', label=r'$\Delta(-\log\mathcal{L}+$ parameter term$)$')
    a1.axhline(0, color='k', lw=1)
    a1.set_xticks(xs)
    a1.set_xticklabels([f'{pretty(NAMES[j])} ({snr[NAMES[j]]:.1f})' for j in order], rotation=75, fontsize=11)
    a1.set_ylabel('best ESR $-$ NFW [nats]')
    a1.set_xlabel('cluster (signal-to-noise), ordered by signal-to-noise')
    a1.legend(loc='lower left')
    a1.set_title(r'Rank 1 against NFW, per cluster  (negative = ESR better)', fontsize=15)
    yl = [x[0] for x in loo]
    cols = ['C0' if x[1] == 0 else 'C3' for x in loo]
    a2.scatter([snr[c] for c in NAMES], yl, c=cols, s=60, zorder=3)
    for j, c in enumerate(NAMES):
        if loo[j][1] != 0:
            a2.annotate(pretty(c), (snr[c], yl[j]), fontsize=10, xytext=(4, 4), textcoords='offset points')
    a2.axhline(138.26 - nfw_DL, color='k', ls='--', lw=1.2, label=f'all clusters ({138.26 - nfw_DL:.1f})')
    a2.set_xlabel('signal-to-noise of the omitted cluster')
    a2.set_ylabel(r'$\Delta L(D)$, rank 1 $-$ NFW')
    a2.set_title('Leave one cluster out', fontsize=15)
    from matplotlib.lines import Line2D
    a2.legend(handles=[Line2D([], [], color='k', ls='--', label=f'all clusters ({138.26 - nfw_DL:.1f})'),
                       Line2D([], [], marker='o', ls='', color='C0', label='rank 1 still first'),
                       Line2D([], [], marker='o', ls='', color='C3', label='another function first')], loc='lower right')
    fig.tight_layout()
    save(fig, 'per_cluster_vs_nfw')
    pd.DataFrame({'cluster': NAMES, 'SNR': [snr[c] for c in NAMES], 'd_negloglike': d_nll, 'd_negloglike_plus_codelen': d_tot,
                  'loo_dDL_best_minus_NFW': yl, 'loo_first_function': [x[2] for x in loo]}).to_csv(
        f'{OUT}/per_cluster_vs_nfw.csv', index=False)


# ---------------------------------------------------------------- 2
def best_params():
    p = pd.read_csv(f'{HERE}/results_final/masses/inputs/all_params_combined.csv')
    out = {}
    for f, _ in FUNCS[:3]:
        s = p[p.Function == f].set_index('ClusterIndex')
        out[f] = {NAMES[i]: s.loc[i, ['a0', 'a1', 'a2', 'a3']].values.astype(float) for i in s.index}
    n = nfw_params()
    out[FUNCS[3][0]] = {c: np.array([n.loc[c, 'a0'], n.loc[c, 'a1'], 0, 0]) for c in NAMES}
    return out


def fig_slopes(snr, r200):
    P = best_params()
    style()
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6), sharey=True)
    cmap = plt.get_cmap('viridis')
    norm = matplotlib.colors.Normalize(vmin=min(snr.values()), vmax=max(snr.values()))
    xg = np.geomspace(0.05, 3, 200)
    for ax, (f, lab) in zip(axes, FUNCS):
        fn, k = lam(f)
        G_ = np.full((len(NAMES), xg.size), np.nan)
        for j, c in enumerate(NAMES):
            if f == FUNCS[3][0] and c == 'rxj1532':
                continue                                  # NFW scale radius unresolved (theta1 = 0)
            R = pd.read_csv(f'{DATA}/{c}_ESD.csv').R_mpc.values
            r = np.geomspace(R.min(), R.max(), 300)
            with np.errstate(all='ignore'):
                y = np.asarray(fn(r, *P[f][c][:k]), float) * np.ones_like(r)
            g = np.gradient(np.log(y), np.log(r))
            ax.plot(r / r200[c], g, color=cmap(norm(snr[c])), lw=1.3, alpha=0.85)
            G_[j] = np.interp(np.log(xg), np.log(r / r200[c]), g, left=np.nan, right=np.nan)
        for v in (-1, -2, -3):
            ax.axhline(v, color='0.7', ls=':', lw=1, zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(0.05, 3)
        ax.set_ylim(-5, 0)
        ax.set_title(lab, fontsize=15)
        ax.set_xlabel(r'$r/r_{200}$')
    axes[0].set_ylabel(r'$\gamma = \mathrm{d}\ln\rho/\mathrm{d}\ln r$')
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cax = fig.add_axes([0.94, 0.17, 0.012, 0.7])
    fig.colorbar(sm, cax=cax, label='signal-to-noise')
    save(fig, 'slope_profiles')


# ---------------------------------------------------------------- 3
def fig_truncation(snr, r200):
    f2 = FUNCS[1][0]
    n = nfw_params()
    rows = []
    for c in NAMES:
        S = None
        for e in np.load(f'{ESR_DIR}/mcmc_results_cluster_{c}.npz', allow_pickle=True)['mcmc_results']:
            if e['func'] == f2:
                S = np.asarray(e['sampled_params'], float)
        best = best_params()[f2][c]
        t1 = np.abs(S[:, 1])
        with np.errstate(all='ignore'):
            rt = np.where(t1 > 1, 1 / np.log(t1), np.inf)
        ns = np.abs(np.asarray(np.load(f'{NFW_DIR}/nfw_results_{c}.npz', allow_pickle=True)['mcmc_samples_all'], float)[:, 1])
        rows.append(dict(cluster=c, SNR=snr[c], r200=r200[c], truncated=abs(best[1]) > 1,
                         rt_med=np.nanmedian(rt), rt_lo=np.nanpercentile(rt, 16), rt_hi=np.nanpercentile(rt, 84),
                         frac_finite=np.mean(np.isfinite(rt)),
                         rs_med=np.median(ns), rs_lo=np.percentile(ns, 16), rs_hi=np.percentile(ns, 84),
                         rs_best=abs(n.loc[c, 'a1'])))
    d = pd.DataFrame(rows)
    d.to_csv(f'{OUT}/truncation_scale.csv', index=False)
    tr = d[d.truncated & (d.cluster != 'rxj1532')]
    from scipy.stats import spearmanr
    print('  truncated clusters:', len(d[d.truncated]), ' Spearman r_t vs r_s: %.2f (p=%.2f), r_t vs r200: %.2f (p=%.2f)' % (
        *spearmanr(tr.rt_med, tr.rs_med), *spearmanr(tr.rt_med, tr.r200)))
    print('  median r_t/r_s = %.2f, r_t/r200 = %.2f' % (np.median(tr.rt_med / tr.rs_med), np.median(tr.rt_med / tr.r200)))
    style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    cmap = plt.get_cmap('viridis')
    norm = matplotlib.colors.Normalize(vmin=d.SNR.min(), vmax=d.SNR.max())
    for ax, (xc, xlo, xhi, xl) in zip(axes, (('rs_med', 'rs_lo', 'rs_hi', r'NFW scale radius $r_\mathrm{s}$ [Mpc]'),
                                             ('r200', None, None, r'$r_{200}$ [Mpc]'))):
        for r in d.itertuples():
            if r.cluster == 'rxj1532' and xc == 'rs_med':
                continue
            x = getattr(r, xc)
            xerr = None if xlo is None else [[x - getattr(r, xlo)], [getattr(r, xhi) - x]]
            col = cmap(norm(r.SNR))
            if r.truncated:
                ax.errorbar(x, r.rt_med, yerr=[[r.rt_med - r.rt_lo], [r.rt_hi - r.rt_med]], xerr=xerr, fmt='o', ms=8,
                            color=col, ecolor=col, elinewidth=1.5, capsize=2)
            else:   # rank 2 is isothermal: no truncation within the data
                ax.plot(x, 3.0, '^', ms=9, color=col, mfc='none', mew=2)
            if r.truncated and xc == 'rs_med':
                ax.annotate(pretty(r.cluster), (x, r.rt_med), fontsize=10, xytext=(6, -12),
                            textcoords='offset points', color='0.3')
        if xc == 'rs_med':
            lim = (0.04, 3.5)
            ax.plot(lim, lim, color='k', ls='--', lw=1, label=r'$r_t=r_\mathrm{s}$')
            ax.plot(lim, [1.39 * v for v in lim], color='k', ls=':', lw=1.5, label=r'$r_t=1.39\,r_\mathrm{s}$ (median)')
        ax.set(xscale='log', yscale='log', xlim=(0.04, 2.0) if xc == 'rs_med' else (1.3, 3.0), ylim=(0.08, 4.0))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if xc == 'r200':
            ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1.5, 2, 2.5, 3]))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['1.5', '2', '2.5', '3']))
        ax.set_xlabel(xl)
        ax.set_ylabel(r'rank-2 truncation radius $r_t$ [Mpc]')
    axes[1].text(0.03, 0.03, r'open triangles (top): rank 2 isothermal, $r_t\to\infty$', transform=axes[1].transAxes,
                 va='bottom', fontsize=12)
    axes[0].legend(loc='lower right')
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes([0.93, 0.15, 0.012, 0.75])
    fig.colorbar(sm, cax=cax, label='signal-to-noise')
    save(fig, 'truncation_scale')


# ---------------------------------------------------------------- 4
def fig_data(snr, z):
    style()
    picks = [min(snr, key=snr.get), sorted(snr, key=snr.get)[len(snr) // 2], max(snr, key=snr.get)]
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.2))
    for ax, c in zip(axes[:3], picks):
        d = pd.read_csv(f'{DATA}/{c}_ESD.csv')
        ax.errorbar(d.R_mpc, d.ESD, d.err_ESD, fmt='o', color='k', ms=5, elinewidth=1.5, capsize=3)
        ax.axhline(0, color='C0', ls='--', lw=1)
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 1, 2, 5]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.3', '0.5', '1', '2', '5']))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r'$R$ [Mpc]')
        ax.set_title(f'{pretty(c)}  ($z={z[c]:.2f}$, SNR $={snr[c]:.1f}$)', fontsize=15)
    axes[0].set_ylabel(r'$\Delta\Sigma\ [10^{12}\,\mathrm{M_\odot/Mpc^2}]$')
    v = np.array(list(snr.values()))
    axes[3].hist(v, bins=np.arange(2, 14, 1), color='C0', alpha=0.8, edgecolor='k')
    axes[3].axvline(np.median(v), color='k', ls='--', label=f'median {np.median(v):.1f}')
    axes[3].set_xlabel('signal-to-noise')
    axes[3].set_ylabel('number of clusters')
    axes[3].legend()
    fig.tight_layout()
    save(fig, 'data_overview')


# ---------------------------------------------------------------- 5
def fig_umetsu(snr):
    """ESR and our NFW masses against the published Umetsu et al. (2014) M200c (10^14 Msun, h=0.7; checked:
    our U14-style NFW fit reproduces them to +0.004 dex in the median)."""
    u = pd.read_csv(f'{OUT}/data/umetsu2014_table_combined.csv')
    m = pd.read_csv(f'{HERE}/results_final/masses/final_plots/mass_table.csv')
    d = m.merge(u, left_on='cluster', right_on='filename')
    d['U'] = d.M200c * 1e14
    d['Ue'] = d.M200c_err * 1e14
    style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    cmap = plt.get_cmap('viridis')
    norm = matplotlib.colors.Normalize(vmin=d.SNR.min(), vmax=d.SNR.max())
    panels = (('ESR', 'ESR_16', 'ESR_84', r'$M_{200}^\mathrm{ESR}$ [$M_\odot$]', 'ESR mixture'),
              ('NFW_Mc_cut', 'NFW_Mc_cut_16', 'NFW_Mc_cut_84', r'$M_{200}^\mathrm{NFW}$ ($R\leq2.857$ Mpc, U14 priors) [$M_\odot$]',
               'our NFW fit as in U14'))
    for ax, (y, lo, hi, yl, tit) in zip(axes, panels):
        for r in d.itertuples():
            col = cmap(norm(r.SNR))
            yv = getattr(r, y)
            ax.errorbar(r.U, yv, xerr=r.Ue, yerr=[[yv - getattr(r, lo)], [getattr(r, hi) - yv]], fmt='o', ms=8,
                        color=col, ecolor=col, elinewidth=1.3, capsize=2, alpha=0.9)
            if abs(np.log10(yv / r.U)) > 0.2:
                ax.annotate(pretty(r.cluster), (r.U, yv), fontsize=10, xytext=(6, 4), textcoords='offset points')
        lim = (2e14, 1e16)
        ax.plot(lim, lim, 'k--', lw=1)
        rr = np.log10(d[y] / d.U)
        ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim)
        ax.set_xlabel(r'$M_{200}$ Umetsu et al. (2014) [$M_\odot$]')
        ax.set_ylabel(yl)
        ax.set_title(f'{tit}: median offset {np.median(rr):+.2f} dex', fontsize=14)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes([0.93, 0.15, 0.012, 0.75])
    fig.colorbar(sm, cax=cax, label='signal-to-noise')
    save(fig, 'masses_vs_umetsu2014')
    print('  median log10 ratio to U14: ESR %+.3f, NFW(a0,a1) %+.3f, NFW Mc full %+.3f, NFW Mc cut %+.3f' % tuple(
        np.median(np.log10(d[c] / d.U)) for c in ('ESR', 'NFW_a0a1', 'NFW_Mc_full', 'NFW_Mc_cut')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='per_cluster_vs_nfw,slope_profiles,truncation_scale,data_overview,masses_vs_umetsu2014')
    a = ap.parse_args()
    snr, z, r200 = cluster_info()
    todo = a.only.split(',')
    if 'data_overview' in todo:
        fig_data(snr, z)
    if 'slope_profiles' in todo:
        fig_slopes(snr, r200)
    if 'truncation_scale' in todo:
        fig_truncation(snr, r200)
    if 'per_cluster_vs_nfw' in todo:
        fig_per_cluster(snr)
    if 'masses_vs_umetsu2014' in todo:
        fig_umetsu(snr)


if __name__ == '__main__':
    main()
