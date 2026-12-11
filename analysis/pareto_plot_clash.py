"""
Pareto plot for the CLASH ESR run with the standard profiles added, in the style of the
CLASH paper's pareto_CLASH.png. Adapted from MIGHTEE_ESR/pareto_plot_mightee.py: the
algorithm (best-per-complexity with cross-complexity de-duplication), the reference
(minimum over everything plotted), colours, axes and output are kept; only the inputs
change.

One panel, complexity on x: Delta L(D) of the best ESR function at each complexity on the
left axis (red) and -Delta log L of the best-fitting one on the right axis (blue), both
relative to the minimum over everything plotted. The standard profiles are drawn at their
complexity in both colours (red: their DL, blue: their -logL), one marker shape per
profile, with a black-marker legend above the plot.

Inputs (all from the re-optimised, verified CLASH results):
  ESR functions: each function at EVERY complexity where it occurs in final_<c>.dat, with
    DL   = converged, quadrature-checked DL (codelen recomputed) with that complexity's
           ayfeyn,
    -logL= its best (unpinned) fit, including the 1000-restart certified values;
  plus the verified best-likelihood functions (likelihood_front.py / certify_likelihood.py),
    which enter the -logL curve only (no DL computed for them).
  Standard profiles: converged fits (complexity, function and aifeyn from
    common_profiles/all_profiles_best.txt).

Usage:
    python pareto_plot_clash.py                      # comps 5-10, profiles of the paper
    python pareto_plot_clash.py --comps 3,4,5,6,7,8,9,10 --profiles gNFW,NFW,Isothermal,pISO,Einasto,Burkert
"""
import argparse
import bisect
import glob
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import overnight  # noqa: E402  (results access: all_final, OUT, TABLES)
import reopt_top  # noqa: E402

# Same colours as the CLASH paper figure (matplotlib Set1)
CM = plt.get_cmap("Set1")
DL_COLOR, LOGL_COLOR = CM(0), CM(1)

# marker per profile, as in the CLASH paper figure (complexity comes from the profiles file)
PROFILE_MARKER = {"gNFW": "x", "Isothermal": "s", "pISO": "D", "Einasto": "o", "NFW": "P",
                  "Burkert": "v", "DZ": "^", "DC14": "*"}
PAPER_PROFILES = "gNFW,NFW,Isothermal,pISO,Einasto"   # the five in pareto_CLASH.png, in its legend order
# style of the paper figure: thin lines, small markers, 9 pt text
FONT_SIZE, LINE_W, MARKER_MS, PROFILE_S, LEGEND_MS = 9, 1.3, 4, 40, 5
plt.rcParams.update({"font.size": FONT_SIZE})


def esr_rows(comps):
    """[(comp, fn, DL, nll)] for every verified function at every complexity it occurs at."""
    finals = overnight.all_final()
    best_nll = {}
    for p in glob.glob(f"{overnight.OUT}/*_converged.jsonl"):
        for s in overnight.read_jsonl(p):
            if s.get("is_profile"):
                continue
            t = sum(s["nll_fine_clusters"])
            if t == t and t < best_nll.get(s["fn"], math.inf):
                best_nll[s["fn"]] = t
    lik = {o["fn"]: o for o in overnight.read_jsonl(f"{overnight.OUT}/lik_front_quad.jsonl")
           if o["status"] == "OK"} if os.path.exists(f"{overnight.OUT}/lik_front_quad.jsonl") else {}
    rows = []
    for comp in comps:
        for r in reopt_top.build_pool([comp], top=None):
            fn = r["fn"]
            rec = finals.get(fn)
            if rec is not None and rec["status"] == "OK" and math.isfinite(rec["DL_rank"]):
                DL = rec["DL_rank"] - rec["ayfeyn"] + r["ayfeyn"]
                rows.append((comp, fn, DL, best_nll.get(fn, rec["nll_final"])))
            elif fn in lik:
                rows.append((comp, fn, math.nan, best_nll.get(fn, lik[fn]["nll_5000"])))
    return rows


def esr_per_comp(rows, dedup=True, dup_tol=0.05):
    """{comp: dict(DL, nll, fn_DL, fn_nll, removed)}: best DL and best -logL at each complexity.

    As pareto_plot_mightee.esr_per_comp: with dedup (default), a function whose summed -logL
    matches (within dup_tol) one already kept is a re-appearance of the same fit and is
    dropped; functions are visited from the lowest complexity up, and by DL within a
    complexity, so each fit is kept where it first (most cheaply) appears and each
    complexity shows its best NEW function. Rows without a DL (best-likelihood-only) take
    part in the -logL curve only.
    """
    rows = sorted(rows, key=lambda t: (t[0], t[2] if math.isfinite(t[2]) else math.inf))
    kept_nll, first_by_nll = [], {}
    out, removed = {}, {}
    for comp, fn, DL, nll in rows:
        if dedup:
            k = bisect.bisect_left(kept_nll, nll - dup_tol)
            if k < len(kept_nll) and kept_nll[k] <= nll + dup_tol:
                if comp not in out:
                    orig = first_by_nll.get(round(kept_nll[k], 6))
                    removed.setdefault(comp, []).append((fn, orig))
                continue
            bisect.insort(kept_nll, nll)
            first_by_nll[round(nll, 6)] = (fn, comp)
        e = out.setdefault(comp, dict(DL=math.inf, nll=math.inf, fn_DL=None, fn_nll=None))
        if math.isfinite(DL) and DL < e["DL"]:
            e["DL"], e["fn_DL"] = DL, fn
        if nll < e["nll"]:
            e["nll"], e["fn_nll"] = nll, fn
    for comp, e in out.items():
        e["removed"] = removed.get(comp, [])
    return {c: e for c, e in out.items() if math.isfinite(e["DL"])}


def profile_aifeyn():
    """{profile: (aifeyn, complexity)} of the ESR library convention (profile_aifeyn.py); {} if absent."""
    path = os.path.join(BASE_DIR, "results_sqrt_grid", "reoptimised", "profile_aifeyn.csv")
    if not os.path.exists(path):
        return {}
    import csv
    return {r["profile"]: (float(r["aifeyn_esr"]), int(r["complexity_esr"])) for r in csv.DictReader(open(path))}


def profile_values(names):
    """{name: (complexity, DL, -logL)} at the converged fit of each standard profile; function cost
    = the ESR library's aifeyn of the profile (profile_aifeyn.csv), not the stored string-parse value."""
    profs = overnight.all_final(profiles=True)
    pa = profile_aifeyn()
    best = {}
    for p in glob.glob(f"{overnight.OUT}/*_converged.jsonl"):
        for s in overnight.read_jsonl(p):
            if s.get("is_profile"):
                t = sum(s["nll_fine_clusters"])
                if t == t and t < best.get(s["fn"], math.inf):
                    best[s["fn"]] = t
    out = {}
    for rec in profs.values():
        if rec["profile"] in names and rec["status"] == "OK":
            comp, DL = int(rec["comp"]), rec["DL_rank"]
            if rec["profile"] in pa:
                ay, comp = pa[rec["profile"]]
                DL = DL - rec["ayfeyn"] + ay
            out[rec["profile"]] = (comp, DL, best.get(rec["fn"], rec["nll_final"]))
    return out


def make_figure(esr, profs, save_base):
    comps = np.array(sorted(esr))
    esr_DL = np.array([esr[c]["DL"] for c in comps])
    esr_nll = np.array([esr[c]["nll"] for c in comps])
    placed = {n: v[0] for n, v in profs.items()}
    DL0 = min([np.nanmin(esr_DL)] + [profs[n][1] for n in placed if np.isfinite(profs[n][1])])
    nll0 = min([np.nanmin(esr_nll)] + [profs[n][2] for n in placed])

    fig, ax1 = plt.subplots(1, 1, figsize=(5.8, 4.4))
    ax2 = ax1.twinx()
    ax1.plot(comps, esr_DL - DL0, marker="o", color=DL_COLOR, ms=MARKER_MS, lw=LINE_W)
    ax2.plot(comps, esr_nll - nll0, marker="o", color=LOGL_COLOR, ms=MARKER_MS, lw=LINE_W)

    for name, comp in placed.items():
        _, DL, nll = profs[name]
        marker = PROFILE_MARKER.get(name, "o")
        if np.isfinite(DL):
            ax1.scatter([comp], [DL - DL0], marker=marker, s=PROFILE_S, color=DL_COLOR, zorder=4)
        ax2.scatter([comp], [nll - nll0], marker=marker, s=PROFILE_S, color=LOGL_COLOR, zorder=4)

    ax1.set_xlabel("Complexity")
    ax1.set_ylabel(r"$\Delta L \left( D \right)$", color=DL_COLOR)
    ax2.set_ylabel(r"$-\Delta \log \mathcal{L}$", color=LOGL_COLOR)
    ax1.tick_params(axis="y", colors=DL_COLOR)
    ax2.tick_params(axis="y", colors=LOGL_COLOR)
    ax2.spines["left"].set_color(DL_COLOR)
    ax2.spines["right"].set_color(LOGL_COLOR)
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    all_x = list(comps) + list(placed.values())
    ax1.set_xticks(range(int(min(all_x)), int(max(all_x)) + 1))

    handles = [plt.Line2D([], [], color="black", lw=0, marker=PROFILE_MARKER.get(n, "o"), ms=LEGEND_MS, label=n)
               for n in placed]
    if handles:
        ax1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
                   frameon=False, handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{save_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f"{save_base}.pdf", placed


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comps", default="5,6,7,8,9,10")
    p.add_argument("--profiles", default=PAPER_PROFILES, help="Comma-separated profile names.")
    p.add_argument("--out", default=None, help="Output base name (default: <results>/pareto_with_standard_profiles).")
    p.add_argument("--no-dedup", action="store_true", help="Keep functions that re-appear "
                   "(same summed -logL) at a higher complexity.")
    p.add_argument("--dup-tol", type=float, default=0.05, help="Two functions are the same fit "
                   "if their summed -logL differ by at most this (default 0.05 nats).")
    return p.parse_args()


def main():
    args = _parse_args()
    comps = [int(c) for c in args.comps.split(",")]
    names = [n.strip() for n in args.profiles.split(",") if n.strip()]
    esr = esr_per_comp(esr_rows(comps), dedup=not args.no_dedup, dup_tol=args.dup_tol)
    pv = profile_values(names)   # legend in the order given by --profiles (paper order)
    profs = {n: pv[n] for n in names if n in pv and min(comps) <= pv[n][0] <= max(comps)}
    save_base = args.out or os.path.join(overnight.MIRROR, "pareto_with_standard_profiles")
    path, placed = make_figure(esr, profs, save_base)

    print(f"comps {sorted(esr)}")
    DL0 = min([e["DL"] for e in esr.values()] + [v[1] for v in profs.values()])
    nll0 = min([e["nll"] for e in esr.values()] + [v[2] for v in profs.values()])
    for c in sorted(esr):
        e = esr[c]
        print(f"  comp {c:2d}: best DL   {e['DL']:9.2f} (dDL {e['DL'] - DL0:7.2f})  {e['fn_DL']}")
        print(f"           best -logL {e['nll']:9.2f} (-dlogL {e['nll'] - nll0:6.2f})  {e['fn_nll']}")
        for fn, orig in e["removed"]:
            was = f"{orig[0]} (comp {orig[1]})" if orig else "an earlier function"
            print(f"           removed as duplicate: {fn}  == {was}")
    for n, (c, DL, nll) in profs.items():
        print(f"  {n:12s}: comp {c:2d}  DL {DL:9.2f} (dDL {DL - DL0:7.2f})   -logL {nll:9.2f} (-dlogL {nll - nll0:6.2f})")
    print(f"  Saved: {path} (+ .png)")


if __name__ == "__main__":
    main()
