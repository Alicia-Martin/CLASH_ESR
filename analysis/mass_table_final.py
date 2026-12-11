"""Per-cluster M200 table for CLASH: ESR mixture (functions to 99.99% of Prel, as
final_mass_plot_clash.py) vs NFW (a0,a1), NFW (M200,c200) full range and Umetsu cut.
Uses final_mass_plot_clash.py's loaders, so the numbers are the ones in the plots.
Output: results_final/masses/final_plots/mass_table.{csv,txt}
"""
import csv
import os

import numpy as np

import final_mass_plot_final as F


def med(s):
    m, lo, hi = F.summary(s)
    return m, lo, hi


def main():
    rng = np.random.default_rng(F.RNG_SEED)
    esr = F.load_esr_masses(F.ESR_MASS_DIR, F.N_DRAW, rng)
    a0a1 = F.load_nfw_a0a1_masses(F.NFW_A0A1_DIR)
    mc = F.load_nfw_mc_masses(F.NFW_MC_DIR)
    snr = F.load_snr_by_cluster(F.SNR_FILE)
    names = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cluster_names.txt')).read().split()
    os.makedirs(F.OUTDIR, exist_ok=True)
    rows = []
    for n in names:
        r = {'cluster': n, 'SNR': snr.get(n, np.nan)}
        for key, s in (('ESR', esr.get(n)), ('NFW_a0a1', a0a1.get(n, (None,))[0]),
                       ('NFW_Mc_full', (mc.get(n) or {}).get('full')), ('NFW_Mc_cut', (mc.get(n) or {}).get('cut'))):
            m, lo, hi = med(s) if s is not None else (np.nan,) * 3
            r[key], r[key + '_16'], r[key + '_84'] = m, lo, hi
        r['NFW_a0a1_robust'] = a0a1[n][1] if n in a0a1 else None
        r['log10_ESR_over_NFW_a0a1'] = np.log10(r['ESR'] / r['NFW_a0a1'])
        r['log10_ESR_over_NFW_Mc_cut'] = np.log10(r['ESR'] / r['NFW_Mc_cut'])
        rows.append(r)
    keys = list(rows[0].keys())
    with open(os.path.join(F.OUTDIR, 'mass_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    from prettytable import PrettyTable
    pt = PrettyTable(['Cluster', 'SNR', 'M200 ESR', 'M200 NFW(a0,a1)', 'robust', 'M200 NFW(M,c) full',
                      'M200 NFW(M,c) R<=2.857', 'log ESR/NFW(a0,a1)', 'log ESR/NFW cut'])

    def fmt(r, k):
        if not np.isfinite(r[k]):
            return '-'
        return f"{r[k] / 1e15:.2f} +{(r[k + '_84'] - r[k]) / 1e15:.2f} -{(r[k] - r[k + '_16']) / 1e15:.2f}"
    for r in rows:
        pt.add_row([r['cluster'], f"{r['SNR']:.1f}", fmt(r, 'ESR'), fmt(r, 'NFW_a0a1'), r['NFW_a0a1_robust'],
                    fmt(r, 'NFW_Mc_full'), fmt(r, 'NFW_Mc_cut'), f"{r['log10_ESR_over_NFW_a0a1']:+.3f}",
                    f"{r['log10_ESR_over_NFW_Mc_cut']:+.3f}"])
    lr = np.array([r['log10_ESR_over_NFW_a0a1'] for r in rows])
    lc = np.array([r['log10_ESR_over_NFW_Mc_cut'] for r in rows])
    txt = ('M200 in 1e15 Msun (median +84 -16 percentile)\n' + str(pt) +
           f"\nmedian log10(ESR/NFW(a0,a1)) = {np.nanmedian(lr):+.3f}   "
           f"median log10(ESR/NFW(M,c) cut) = {np.nanmedian(lc):+.3f}\n")
    open(os.path.join(F.OUTDIR, 'mass_table.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
