#!/usr/bin/env python3
"""ESR masses from results_final/masses/esr, plots to results_final/masses/final_plots.

Final paper mass-comparison plots: ESR best-function masses vs. NFW, in three
flavours -- NFW(a0,a1) [robust clusters only], NFW(M200,c200) full range, and
NFW(M200,c200) cut to R<=2.857 Mpc (Umetsu-style baseline). Each plot follows the
mass_results_2.ipynb layout: scatter + roxy (mnr) best-fit band on top, KDE of the
log10 mass ratio on the bottom, SNR colorbar if available.
"""
import os
import glob
import re
import numpy as np
import sys as _sys
if not hasattr(np, '_core'):     # numpy 1 (the Python with roxy) reading the numpy-2 pickles of the mass runs
    import numpy.core as _nc
    _sys.modules['numpy._core'] = _nc
    for _m in ('multiarray', 'numeric', 'umath', '_multiarray_umath', 'fromnumeric', 'records'):
        if hasattr(_nc, _m):
            _sys.modules[f'numpy._core.{_m}'] = getattr(_nc, _m)
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import norm
from roxy.regressor import RoxyRegressor

# ============================================================
# CONFIG
# ============================================================
_MASSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_sqrt_grid", "reoptimised", "masses")
ESR_MASS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_final", "masses", "esr")   # FINAL results
NFW_A0A1_DIR = os.path.join(_MASSES, "nfw_individual")
NFW_MC_DIR = os.path.join(_MASSES, "nfw_Mc_individual")
SNR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "CLASH_fixed_cosmo", "cluster_SNR.txt")

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_final", "masses", "final_plots")

# Number of posterior draws used to build the ESR mixture per cluster
N_DRAW = 40000

# Keep ESR functions until cumulative Prel reaches this fraction
PREL_CUTOFF = 0.9999

RNG_SEED = 1234


# ============================================================
# Generic helpers
# ============================================================
def clean_samples(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x) & (x > 0)]


def summary(samples):
    samples = clean_samples(samples)
    if samples.size == 0:
        return np.nan, np.nan, np.nan
    lo, med, hi = np.percentile(samples, [16, 50, 84])
    return med, lo, hi


def load_snr_by_cluster(snr_file):
    if not os.path.exists(snr_file):
        return {}
    snr = {}
    with open(snr_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, val = line.split()
            snr[name] = float(val)
    return snr


# ============================================================
# ESR mass loading (mass_results_cluster_{name}.npz, mass_samples_by_func)
# ============================================================
def discover_esr_mass_files(mass_dir):
    return sorted(glob.glob(os.path.join(mass_dir, "mass_results_cluster_*.npz")))


def esr_cluster_name_from_path(path):
    base = os.path.basename(path)
    m = re.match(r"mass_results_cluster_(.+)\.npz$", base)
    if not m:
        raise ValueError(f"Could not parse cluster name from {path}")
    return m.group(1)


def is_nfw_like(func_name):
    func_name = str(func_name)
    return "NFW" in func_name or "pow(Abs(a1) + x,2)*x" in func_name or "pow((Abs(a1) + x),2)*x" in func_name


def pick_esr_entries(entries, prel_cutoff=PREL_CUTOFF):
    usable = []
    for e in entries:
        if is_nfw_like(e.get("func", "")):
            continue
        samples = clean_samples(e.get("M200_samples", []))
        prel = float(e.get("Prel", 0.0))
        if samples.size:
            usable.append({"func": str(e.get("func", "")), "Prel": max(0.0, prel), "M200_samples": samples})

    if not usable:
        return []

    usable.sort(key=lambda d: d["Prel"], reverse=True)
    total = sum(d["Prel"] for d in usable)
    if total <= 0:
        return usable

    kept, cum = [], 0.0
    for e in usable:
        kept.append(e)
        cum += e["Prel"]
        if cum / total >= prel_cutoff:
            break
    return kept


def draw_esr_mixture_samples(esr_entries, n_draw, rng):
    if not esr_entries:
        return np.array([])
    weights = np.array([float(e["Prel"]) for e in esr_entries], dtype=float)
    if np.all(weights <= 0):
        weights = np.ones_like(weights)
    weights = weights / weights.sum()

    choice = rng.choice(len(esr_entries), size=n_draw, replace=True, p=weights)
    out = np.empty(n_draw, dtype=float)
    for i, idx in enumerate(choice):
        samples = clean_samples(esr_entries[idx]["M200_samples"])
        out[i] = rng.choice(samples)
    return clean_samples(out)


def load_esr_masses(mass_dir, n_draw, rng):
    """Returns dict: cluster_name -> M200 sample array (mixture over ESR functions)."""
    out = {}
    for path in discover_esr_mass_files(mass_dir):
        cluster = esr_cluster_name_from_path(path)
        data = np.load(path, allow_pickle=True)
        entries = data["mass_samples_by_func"].tolist()
        esr_entries = pick_esr_entries(entries)
        if not esr_entries:
            print(f"[esr skip] {cluster}: no usable ESR entries")
            continue
        samples = draw_esr_mixture_samples(esr_entries, n_draw, rng)
        if samples.size == 0:
            print(f"[esr skip] {cluster}: empty samples")
            continue
        out[cluster] = samples
    return out


# ============================================================
# NFW (a0,a1) mass loading
# ============================================================
def load_nfw_a0a1_masses(nfw_dir):
    """Returns dict: cluster_name -> (M200_samples, mass_robust)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(nfw_dir, "nfw_results_*.npz"))):
        name = os.path.basename(path).replace("nfw_results_", "").replace(".npz", "")
        d = np.load(path, allow_pickle=True)
        samples = clean_samples(d["M200_samples"])
        if samples.size == 0:
            continue
        robust = d["mass_robust"]
        robust = bool(robust.item()) if hasattr(robust, "item") and robust.item() is not None else bool(robust)
        # an NFW fit with an unresolved scale radius (rho ~ r^-3) has an M200 set by the inner cut-off:
        # flag it via the fraction of M200 below the innermost data radius
        if "frac_extrapolated" in d.files and float(d["frac_extrapolated"]) > 0.5:
            robust = False
        out[name] = (samples, robust)
    return out


# ============================================================
# NFW (M200,c200) mass loading -- full range and cut (Umetsu-style)
# ============================================================
def load_nfw_mc_masses(nfw_mc_dir):
    """Returns dict: cluster_name -> {'full': M200_samples, 'cut': M200_samples_cut or None}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(nfw_mc_dir, "nfw_Mc_results_*.npz"))):
        name = os.path.basename(path).replace("nfw_Mc_results_", "").replace(".npz", "")
        d = np.load(path, allow_pickle=True)
        full = clean_samples(d["M200_samples"])
        cut = clean_samples(d["M200_samples_cut"]) if "M200_samples_cut" in d else np.array([])
        out[name] = {
            "full": full if full.size else None,
            "cut": cut if cut.size else None,
        }
    return out


# ============================================================
# Roxy fit (mnr, matches mass_results_2.ipynb)
# ============================================================
def roxy_fit(log_x, log_y, log_xerr, log_yerr, nwarm=2000, nsamp=10000):
    def my_fun(x, theta):
        return theta[0] * x + theta[1]

    param_names = ["slope", "intercept"]
    theta_init = [1.0, 0.0]
    param_priors = {"slope": [None, None], "intercept": [None, None], "sig": [None, None]}

    reg = RoxyRegressor(my_fun, param_names, theta_init, param_priors)
    reg.optimise(param_names, log_x, log_y, [log_xerr, log_yerr], method="mnr", infer_intrinsic=True)
    samples = reg.mcmc(param_names, log_x, log_y, [log_xerr, log_yerr], nwarm, nsamp, method="mnr")
    return samples


# ============================================================
# Shared plotting routine
# ============================================================
def make_comparison_plot(cluster_names, x_samples_by_cluster, y_samples_by_cluster,
                          snr_by_cluster, xlabel, ylabel, ratio_label, title, outpath,
                          n_draw=N_DRAW, rng=None):
    """x = reference mass (NFW variant), y = ESR mass. One point per cluster (medians +
    16/84 errors), roxy mnr fit in log-log space, KDE of the per-sample log10 ratio."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)

    if len(cluster_names) < 2:
        print(f"[skip plot] '{title}': fewer than 2 clusters with data ({len(cluster_names)})")
        return

    xvals, yvals = [], []
    xerrs_lower, xerrs_upper, yerrs_lower, yerrs_upper = [], [], [], []
    log_ratio_all = []
    snrs_list = []

    for name in cluster_names:
        x_samp = x_samples_by_cluster[name]
        y_samp = y_samples_by_cluster[name]

        x_med, x_lo, x_hi = summary(x_samp)
        y_med, y_lo, y_hi = summary(y_samp)
        if not (np.isfinite(x_med) and np.isfinite(y_med)):
            continue

        xvals.append(x_med)
        yvals.append(y_med)
        xerrs_lower.append(x_med - x_lo)
        xerrs_upper.append(x_hi - x_med)
        yerrs_lower.append(y_med - y_lo)
        yerrs_upper.append(y_hi - y_med)
        snrs_list.append(snr_by_cluster.get(name, np.nan))

        n = min(x_samp.size, y_samp.size, n_draw)
        x_draw = rng.choice(x_samp, size=n, replace=True)
        y_draw = rng.choice(y_samp, size=n, replace=True)
        ratio = y_draw / x_draw
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        log_ratio_all.append(np.log10(ratio))

    if len(xvals) < 2:
        print(f"[skip plot] '{title}': fewer than 2 valid clusters after filtering")
        return

    xvals = np.asarray(xvals)
    yvals = np.asarray(yvals)
    xerrs_lower = np.asarray(xerrs_lower)
    xerrs_upper = np.asarray(xerrs_upper)
    yerrs_lower = np.asarray(yerrs_lower)
    yerrs_upper = np.asarray(yerrs_upper)
    snrs_arr = np.asarray(snrs_list, dtype=float)
    log_ratio_all = np.concatenate(log_ratio_all)

    have_snr = np.isfinite(snrs_arr).any()

    # --- roxy fit in log-log space ---
    log_x = np.log10(xvals)
    log_y = np.log10(yvals)
    log_xerr = (xerrs_lower + xerrs_upper) / (2.0 * xvals * np.log(10))
    log_yerr = (yerrs_lower + yerrs_upper) / (2.0 * yvals * np.log(10))

    samples = roxy_fit(log_x, log_y, log_xerr, log_yerr)
    slope_samples = np.asarray(samples["slope"])
    intercept_samples = np.asarray(samples["intercept"])
    # CLASH: save the roxy fit (log10 M_y = slope * log10 M_x + intercept, intrinsic scatter sig)
    lines = [f"roxy MNR fit for {os.path.basename(outpath)}: log10(M_y/Msun) = slope * log10(M_x/Msun) + intercept",
             f"N clusters = {len(xvals)}; values: median and 16th-84th percentiles of the posterior"]
    for key in ("slope", "intercept", "sig"):
        if key in samples:
            v = np.asarray(samples[key])
            lo, med, hi = np.percentile(v, [16, 50, 84])
            lines.append(f"{key:10s} {med:10.4f}  +{hi - med:.4f} -{med - lo:.4f}")
    # same fit at a pivot mass of 1e15 Msun: log10(M_y/1e15) = slope * log10(M_x/1e15) + offset,
    # offset = intercept + (slope - 1) * 15  (the log10 mass ratio at M_x = 1e15 Msun)
    off = np.asarray(samples["intercept"]) + (np.asarray(samples["slope"]) - 1.0) * 15.0
    lo, med, hi = np.percentile(off, [16, 50, 84])
    lines.append(f"offset at pivot 1e15 Msun: {med:10.4f}  +{hi - med:.4f} -{med - lo:.4f}"
                 f"   [log10(M_y/1e15) = slope * log10(M_x/1e15) + offset]")
    lr_med = np.median(log_ratio_all)
    lines.append(f"median log10(M_y/M_x) over pooled posterior samples = {lr_med:.4f}")
    lines.append(f"median of per-cluster median ratios = {np.median(np.log10(yvals / xvals)):.4f}")
    with open(outpath.replace(".png", "_roxy.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    line_min = np.nanmin(np.concatenate([xvals, yvals])) * 0.5
    line_max = np.nanmax(np.concatenate([xvals, yvals])) * 2.0
    x_pred = np.logspace(np.log10(line_min), np.log10(line_max), 200)
    y_pred_samples = 10 ** (slope_samples[:, None] * np.log10(x_pred)[None, :] + intercept_samples[:, None])
    y_pred_median = np.median(y_pred_samples, axis=0)
    y_pred_p16 = np.percentile(y_pred_samples, 16, axis=0)
    y_pred_p84 = np.percentile(y_pred_samples, 84, axis=0)

    # --- KDE of log ratio (sum-of-Gaussians per-cluster point + full sample spread) ---
    # CLASH: KDE and x-range from the central 99% of the pooled per-sample log ratios. A few
    # posterior samples with tiny NFW masses (macsj1931) give log ratios up to ~+12; they stretched
    # the axis and, through Scott's rule, inflated the KDE bandwidth. The median uses all samples.
    lo_q, hi_q = np.percentile(log_ratio_all, [0.5, 99.5])
    central = log_ratio_all[(log_ratio_all >= lo_q) & (log_ratio_all <= hi_q)]
    grid = np.linspace(lo_q - 0.2, hi_q + 0.2, 1000)
    from scipy.stats import gaussian_kde
    kde_curve = gaussian_kde(central)(grid)

    median_ratio = np.median(log_ratio_all)

    # --- Figure ---
    cm = plt.get_cmap("Set1")
    col_best = cm(0)
    col_kde = cm(1)

    fig = plt.figure(figsize=(7.5, 10))
    if have_snr:
        gs = fig.add_gridspec(2, 2, width_ratios=[0.97, 0.03], height_ratios=[3.5, 1], wspace=0.1, hspace=0.2)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
        cax = fig.add_subplot(gs[0, 1])
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 10), gridspec_kw={"height_ratios": [3.5, 1], "hspace": 0.2})

    xerr = np.vstack([xerrs_lower, xerrs_upper])
    yerr = np.vstack([yerrs_lower, yerrs_upper])

    if have_snr:
        cmap = plt.get_cmap("viridis")
        normal = mcolors.Normalize(vmin=np.nanmin(snrs_arr), vmax=np.nanmax(snrs_arr))
        sc = ax1.scatter(xvals, yvals, c=snrs_arr, cmap=cmap, norm=normal, zorder=5, s=50,
                          edgecolors="black", linewidth=0.5, label="Clusters")
        ax1.errorbar(xvals, yvals, xerr=xerr, yerr=yerr, fmt="none", ecolor="gray", alpha=0.45, zorder=1)
    else:
        ax1.errorbar(xvals, yvals, xerr=xerr, yerr=yerr, fmt="o", ms=6, color="tab:blue",
                      alpha=0.85, ecolor="gray", zorder=5, label="Clusters")

    ax1.plot(x_pred, x_pred, "k--", lw=1.4, label="1:1 relation", zorder=2)
    ax1.plot(x_pred, y_pred_median, color=col_best, linewidth=2, label="Roxy fit", zorder=4)
    ax1.fill_between(x_pred, y_pred_p16, y_pred_p84, color=col_best, alpha=0.25, zorder=3)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(line_min, line_max)
    ax1.set_ylim(line_min, line_max)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(xlabel, fontsize=14)
    ax1.set_ylabel(ylabel, fontsize=14)
    # (no title: paper figure)
    ax1.legend(loc="upper left", fontsize=11)

    ax2.plot(grid, kde_curve, color=col_kde, lw=1.5, label="KDE")
    ax2.fill_between(grid, kde_curve, color=col_kde, alpha=0.15)
    ax2.axvline(0.0, color="black", ls="--", lw=1.4, label="1:1 relation")
    ax2.axvline(median_ratio, color="red", lw=1.6, label=f"Median: {median_ratio:.3f}")
    ax2.set_xlabel(ratio_label, fontsize=13)
    ax2.set_ylabel("Density", fontsize=13)
    ax2.legend(loc="upper left", fontsize=10)

    if have_snr:
        cb = fig.colorbar(sc, cax=cax, orientation="vertical")
        cb.set_label("SNR", fontsize=13)
        cax.yaxis.set_ticks_position("right")

    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {outpath}  ({len(xvals)} clusters)")


# ============================================================
# Main
# ============================================================
import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument('--exclude', default='', help='comma-separated clusters to leave out, e.g. rxj1532,macsj0329')
_ap.add_argument('--suffix', default='', help='appended to the plot file names, e.g. _18clusters')
_ARGS, _ = _ap.parse_known_args()


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    snr_by_cluster = load_snr_by_cluster(SNR_FILE)
    if not snr_by_cluster:
        print(f"[warn] no SNR file found at {SNR_FILE} -- plots will have no colorbar")

    esr_masses = load_esr_masses(ESR_MASS_DIR, N_DRAW, rng)
    excl = {c for c in _ARGS.exclude.split(',') if c}
    if excl:     # CLASH: leave out clusters (e.g. those with frac_extrapolated > 0.5)
        esr_masses = {c: v for c, v in esr_masses.items() if c not in excl}
        print(f'excluded: {sorted(excl)} -> {len(esr_masses)} clusters')
    if not esr_masses:
        print(f"[warn] no ESR mass files found in {ESR_MASS_DIR} -- "
              f"run calculate_M200_best_funcs.py on fixed-cosmo data first. "
              f"Plots will be skipped but the code path is exercised below.")

    nfw_a0a1 = load_nfw_a0a1_masses(NFW_A0A1_DIR)
    nfw_mc = load_nfw_mc_masses(NFW_MC_DIR)

    # ------------------------------------------------------------------
    # Plot 1: ESR vs NFW (a0,a1), robust clusters only
    # ------------------------------------------------------------------
    robust_clusters = sorted(name for name, (_, robust) in nfw_a0a1.items() if robust)
    common_1 = [c for c in robust_clusters if c in esr_masses]
    print(f"NFW(a0,a1) robust clusters: {robust_clusters} ({len(robust_clusters)} total, "
          f"{len(common_1)} with ESR masses available)")

    x_by_cluster_1 = {c: nfw_a0a1[c][0] for c in common_1}
    y_by_cluster_1 = {c: esr_masses[c] for c in common_1}
    make_comparison_plot(
        common_1, x_by_cluster_1, y_by_cluster_1, snr_by_cluster,
        xlabel=r"$M_{200}^{\mathrm{NFW}\,(a_0,a_1)}\;[M_\odot]$",
        ylabel=r"$M_{200}^{\mathrm{ESR}}\;[M_\odot]$",
        ratio_label=r"$\log_{10}(M_{200}^{\mathrm{ESR}}/M_{200}^{\mathrm{NFW}\,(a_0,a_1)})$",
        title="ESR vs. NFW $(a_0,a_1)$ -- robust clusters only",
        outpath=os.path.join(OUTDIR, "esr_vs_nfw_a0a1_robust" + _ARGS.suffix + ".png"),
        rng=rng,
    )

    # ------------------------------------------------------------------
    # Plot 2: ESR vs NFW (M200,c200), full range, all clusters
    # ------------------------------------------------------------------
    common_2 = sorted(c for c in nfw_mc if nfw_mc[c]["full"] is not None and c in esr_masses)
    x_by_cluster_2 = {c: nfw_mc[c]["full"] for c in common_2}
    y_by_cluster_2 = {c: esr_masses[c] for c in common_2}
    make_comparison_plot(
        common_2, x_by_cluster_2, y_by_cluster_2, snr_by_cluster,
        xlabel=r"$M_{200}^{\mathrm{NFW}\,(M_{200},c_{200})}\;[M_\odot]$",
        ylabel=r"$M_{200}^{\mathrm{ESR}}\;[M_\odot]$",
        ratio_label=r"$\log_{10}(M_{200}^{\mathrm{ESR}}/M_{200}^{\mathrm{NFW}\,(M_{200},c_{200})})$",
        title="ESR vs. NFW $(M_{200},c_{200})$ -- full range, all clusters",
        outpath=os.path.join(OUTDIR, "esr_vs_nfw_Mc_full" + _ARGS.suffix + ".png"),
        rng=rng,
    )

    # ------------------------------------------------------------------
    # Plot 3: ESR vs NFW (M200,c200), cut R<=2.857 Mpc (Umetsu-style), all clusters
    # ------------------------------------------------------------------
    common_3 = sorted(c for c in nfw_mc if nfw_mc[c]["cut"] is not None and c in esr_masses)
    x_by_cluster_3 = {c: nfw_mc[c]["cut"] for c in common_3}
    y_by_cluster_3 = {c: esr_masses[c] for c in common_3}
    make_comparison_plot(
        common_3, x_by_cluster_3, y_by_cluster_3, snr_by_cluster,
        xlabel=r"$M_{200}^{\mathrm{NFW}\,(M_{200},c_{200}),\,R\leq2.857\,\mathrm{Mpc}}\;[M_\odot]$",
        ylabel=r"$M_{200}^{\mathrm{ESR}}\;[M_\odot]$",
        ratio_label=r"$\log_{10}(M_{200}^{\mathrm{ESR}}/M_{200}^{\mathrm{NFW,\,cut}})$",
        title="ESR vs. NFW $(M_{200},c_{200})$ -- Umetsu cut $R\\leq2.857$ Mpc, all clusters",
        outpath=os.path.join(OUTDIR, "esr_vs_nfw_Mc_cut" + _ARGS.suffix + ".png"),
        rng=rng,
    )


if __name__ == "__main__":
    main()
