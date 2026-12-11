"""Paper figure: CLASH ESD data for the clusters used in the profile figure (A2261, MACSJ0717, A383)
and the signal-to-noise distribution of CLASH and HSC-XXL.

SNR = linear estimator:
    SNR = sum_i(d_i / s_i^2) / sqrt(sum_i 1 / s_i^2),  d = ESD, s = its error, all radial bins.
CLASH: data/CLASH_fixed_cosmo. HSC: XXL/<n>.txt (rows R, ESD, err; NaN bins dropped as in
WL_likelihood.py), clusters of all_clusters.txt.

  python paper_data_figure.py [--clusters a2261,macsj0717,a383]
Writes results_final/paper_tables/data_CLASH_HSC.{pdf,png} and snr_clash_hsc.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = f'{HERE}/../data/CLASH_fixed_cosmo'
HSC = os.path.dirname(HERE)
NFW_DIR = f'{HERE}/results_sqrt_grid/reoptimised/masses/nfw_individual'
OUT = f'{HERE}/results_final/paper_tables'
NAMES = {'a2261': 'A2261', 'macsj0717': 'MACSJ0717', 'a383': 'A383'}


def load_clash():
    """{cluster: DataFrame(R_mpc, ESD, err_ESD)} from the combined files all_clash_esd.txt (rows R, ESD,
    mask; clusters in cluster_names.txt order) and all_clash_cov_matrix.npy (err = sqrt of the diagonal).
    Same values as <c>_ESD.csv."""
    R, E, _ = [np.array(l.split(), float) for l in open(f'{DATA}/all_clash_esd.txt').read().splitlines()]
    S = np.sqrt(np.diag(np.load(f'{DATA}/all_clash_cov_matrix.npy')))
    starts = [0] + [i for i in range(1, len(R)) if R[i] < R[i - 1]]
    ends = starts[1:] + [len(R)]
    names = open(f'{HERE}/cluster_names.txt').read().split()
    assert len(names) == len(starts)
    return {c: pd.DataFrame({'R_mpc': R[a:b], 'ESD': E[a:b], 'err_ESD': S[a:b]}) for c, a, b in zip(names, starts, ends)}


def snr(d, s):
    w = 1 / s ** 2
    return np.sum(d * w) / np.sqrt(np.sum(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clusters', default='a2261,macsj0717,a383')
    ap.add_argument('--hsc-dir', default=f'{HSC}/XXL', help='folder with <n>.txt (e.g. a local copy)')
    a = ap.parse_args()
    cl = a.clusters.split(',')

    ref_file = f'{DATA}/cluster_SNR.txt'
    ref = ({l.split()[0]: float(l.split()[1]) for l in open(ref_file) if not l.startswith('#')}
           if os.path.exists(ref_file) else {})
    data = load_clash()
    s_clash = {}
    for c, d in data.items():
        s_clash[c] = snr(d.ESD.values, d.err_ESD.values)
        if c in ref:
            assert abs(s_clash[c] - ref[c]) < 1e-3, (c, s_clash[c], ref[c])
    s_hsc = {}
    lst = f'{a.hsc_dir}/all_clusters.txt'
    names = open(lst if os.path.exists(lst) else f'{HSC}/all_clusters.txt').read().split()
    for n in names:
        f = f'{a.hsc_dir}/{n}.txt'
        if not (os.path.exists(f) and os.path.getsize(f) > 0):
            continue
        L = open(f).read().splitlines()
        y, e = np.array(L[1].split(), float), np.array(L[2].split(), float)
        ok = np.isfinite(y)
        s_hsc[n] = snr(y[ok], e[ok])
    pd.DataFrame([('CLASH', k, v) for k, v in s_clash.items()] + [('HSC', k, v) for k, v in s_hsc.items()],
                 columns=['sample', 'cluster', 'SNR']).to_csv(f'{OUT}/snr_clash_hsc.csv', index=False)
    if len(s_hsc) < len(names):
        print(f'WARNING: only {len(s_hsc)}/{len(names)} HSC clusters read (rest missing in {a.hsc_dir})')
    vc, vh = np.array(list(s_clash.values())), np.array(list(s_hsc.values()))
    print(f'CLASH: {len(vc)} clusters, SNR {vc.min():.1f}-{vc.max():.1f}, median {np.median(vc):.1f}')
    print(f'HSC  : {len(vh)} clusters, SNR {vh.min():.1f}-{vh.max():.1f}, median {np.median(vh):.1f}, '
          f'{np.sum(vh > vc.min())} above the lowest CLASH value, {np.sum(vh > np.median(vc))} above the CLASH median')

    plt.rcParams.update({'font.size': 19, 'axes.labelsize': 22, 'legend.fontsize': 17,
                         'xtick.labelsize': 18, 'ytick.labelsize': 18})
    # the cluster panels side by side with a shared y axis (no gap), the SNR histogram apart
    fig = plt.figure(figsize=(25, 7.2))
    gs = fig.add_gridspec(1, len(cl) + 2, width_ratios=[1.25] * len(cl) + [0.30, 1.05], wspace=0.0)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in range(1, len(cl))]
    for i, (ax, c) in enumerate(zip(axes, cl)):
        d = data[c]
        z = float(np.load(f'{NFW_DIR}/nfw_results_{c}.npz', allow_pickle=True)['redshift'])
        ax.errorbar(d.R_mpc, d.ESD, d.err_ESD, fmt='o', ms=8, color='k', elinewidth=2, capsize=4)
        ax.axhline(0, color='k', ls='--', lw=1)
        ax.set_xscale('log')
        ax.set_xlim(0.15, 7.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.5, 1, 2, 5]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.2', '0.5', '1', '2', '5']))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r'$R$ [Mpc]')
        if i:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.text(0.95, 0.95, f'{NAMES.get(c, c)}\n$z={z:.2f}$, SNR$\\,={s_clash[c]:.1f}$', transform=ax.transAxes,
                ha='right', va='top', fontsize=20)
    axes[0].set_ylabel(r'$\Delta\Sigma\ [10^{12}\,\mathrm{M_\odot\,Mpc^{-2}}]$')
    axes[0].set_ylim(-100, 1350)
    ax = fig.add_subplot(gs[0, -1])
    bins = np.arange(np.floor(min(vh.min(), 0)), np.ceil(vc.max()) + 1, 1.0)
    ax.hist(vh, bins=bins, density=True, color='C3', alpha=0.55,
            label=f'HSC-XXL ({len(vh)})' if len(vh) == len(names) else f'HSC-XXL ({len(vh)}/{len(names)})')
    ax.hist(vc, bins=bins, density=True, histtype='step', color='C0', lw=2.5, label=f'CLASH ({len(vc)})')
    ax.axvline(np.median(vh), color='C3', ls='--', lw=2)
    ax.axvline(np.median(vc), color='C0', ls='--', lw=2)
    ax.set_xlabel('signal-to-noise ratio')
    ax.set_ylabel('fraction of clusters')
    ax.set_ylim(0, 0.39)
    ax.legend(loc='upper right', frameon=False)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.14, top=0.97)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/data_CLASH_HSC.pdf')
    fig.savefig(f'{OUT}/data_CLASH_HSC.png', dpi=200)
    print('->', f'{OUT}/data_CLASH_HSC.pdf/.png')


if __name__ == '__main__':
    main()
