"""Bookkeeping between the global/local runs of fit_mixed_params_clash.py (see
glamdring_global_local.sh for the whole sequence).

  select  : from the SCREEN results, the candidates for the converged (full) fits: every
            candidate whose screened DL is within --margin nats of the best DL so far
            (best of: all-local ESR functions in the final table, screened global/local).
            The screen can only overestimate DL (an unconverged fit has a higher -logL;
            observed errors 0.01-0.3 nats), so a few-nat margin loses nothing.
  certify : compares two (or more) full runs of the same candidates (different seeds /
            restarts). A candidate is CONVERGED when the best fit -logL of the runs agree
            within --tol (0.01 nats); the others are written out for another run (more
            restarts, new seed).
  table   : final table (best run per candidate, its DL), merged with the all-local ESR
            ranking -> global_local_final.csv + pretty table.

Result rows are fit_mixed_params' intermediate rows:
  [rank, fn, DL, prel, chi2 (fit -logL, before snapping), codelen, aifeyn, katz,
   a_mean0, 0, a_mean1, 0, divergence, comp, global_indices]
"""
import argparse
import glob
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, 'results_sqrt_grid', 'reoptimised', 'final_combined_dedup')
EVAL_NS = {"np": np, "array": np.array, "inf": np.inf, "nan": np.nan,
           "float32": np.float32, "float64": np.float64, "int64": np.int64}


def read_rows(outdir):
    rows = {}
    for p in glob.glob(os.path.join(outdir, 'intermediate_results', 'results_rank_*.txt')):
        for line in open(p):
            line = line.strip().replace("Array", "np.array")
            if not line:
                continue
            try:
                d = list(eval(line, EVAL_NS))
            except Exception:
                continue
            gi = tuple(int(v) for v in np.atleast_1d(d[-1]))
            key = (d[1], gi, int(d[-2]))
            r = dict(fn=d[1], gi=gi, comp=int(d[-2]), DL=float(d[2]), chi2=float(d[4]),
                     codelen=float(d[5]), aifeyn=float(d[6]))
            if key not in rows or r['chi2'] < rows[key]['chi2']:
                rows[key] = r
    return rows


def esr_best_DL():
    best = math.inf
    for comp in range(1, 11):
        p = os.path.join(FINAL, f'final_{comp}.dat')
        if os.path.exists(p):
            for l in open(p):
                s = l.split(';')
                try:
                    v = float(s[2])
                except (IndexError, ValueError):
                    continue
                if math.isfinite(v):
                    best = min(best, v)
    return best


def all_local_ranks():
    """(function, comp) -> (rank, DL, -logL, codelen) of the same function fitted all-local
    (every parameter per cluster): the final ranking, all_functions_dedup.csv. Rewrites
    removed as duplicates are looked up through duplicates_removed.csv (rank of the kept copy)."""
    import csv
    base = os.path.join(HERE, 'results_sqrt_grid', 'reoptimised')
    out = {}
    for r in csv.DictReader(open(os.path.join(base, 'all_functions_dedup.csv'))):
        out[(r['function'], int(r['comp']))] = (int(r['rank']), float(r['DL']), float(r['negloglike']),
                                                float(r['codelen']))
    dup = os.path.join(FINAL, 'duplicates_removed.csv')
    if os.path.exists(dup):
        for r in csv.DictReader(open(dup)):
            k = (r['kept_function'], int(r['kept_comp']))
            if k in out:
                out.setdefault((r['removed_function'], int(r['removed_comp'])), out[k])
    return out


def write_cands(path, keys):
    with open(path, 'w') as f:
        for fn, gi, comp in keys:
            f.write(f'{fn}|{list(gi)}|{comp}\n')
    print(f'wrote {len(keys)} candidates -> {path}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--screen', required=True, help='outdir of the screen run')
    s.add_argument('--margin', type=float, default=10.0)
    s.add_argument('--top', type=int, default=None,
                   help='instead of --margin: the N lowest screen DLs (the screen DLs are lower bounds '
                        'so the full stage re-scores them)')
    s.add_argument('--out', required=True)
    c = sub.add_parser('certify')
    c.add_argument('--runs', nargs='+', required=True, help='outdirs of the full runs')
    c.add_argument('--tol', type=float, default=0.01)
    c.add_argument('--out', required=True, help='candidates still not converged')
    t = sub.add_parser('table')
    t.add_argument('--runs', nargs='+', required=True)
    t.add_argument('--out', required=True, help='output directory')
    a = ap.parse_args()

    if a.cmd == 'select':
        rows = read_rows(a.screen)
        ok = {k: r for k, r in rows.items() if math.isfinite(r['DL'])}
        ref = min([esr_best_DL()] + [r['DL'] for r in ok.values()])
        if a.top is not None:
            keep = sorted(ok, key=lambda k: ok[k]['DL'])[:a.top]
            print(f'{len(rows)} screened ({len(ok)} finite); best DL {ref:.3f} '
                  f'(all-local ESR best {esr_best_DL():.3f}); top {len(keep)} kept, '
                  f'screen DL up to {ok[keep[-1]]["DL"]:.3f}')
        else:
            keep = sorted((k for k, r in ok.items() if r['DL'] <= ref + a.margin), key=lambda k: ok[k]['DL'])
            print(f'{len(rows)} screened ({len(ok)} finite); best DL {ref:.3f} '
                  f'(all-local ESR best {esr_best_DL():.3f}); {len(keep)} within {a.margin} nats')
        write_cands(a.out, keep)

    elif a.cmd == 'certify':
        runs = [read_rows(d) for d in a.runs]
        keys = set().union(*runs)
        bad, n_ok = [], 0
        for k in sorted(keys):
            v = sorted(r[k]['chi2'] for r in runs if k in r and math.isfinite(r[k]['chi2']))
            if len(v) >= 2 and v[1] - v[0] < a.tol:
                n_ok += 1
            else:
                bad.append(k)
                print(f'NOT converged: {k[0]} {list(k[1])} comp {k[2]}: fits {["%.4f" % x for x in v]}')
        print(f'{n_ok}/{len(keys)} converged (best two runs within {a.tol} nats); {len(bad)} to rerun')
        write_cands(a.out, bad)

    else:
        runs = [read_rows(d) for d in a.runs]
        best = {}
        for r in runs:
            for k, v in r.items():
                if k not in best or v['chi2'] < best[k]['chi2']:
                    best[k] = v
        os.makedirs(a.out, exist_ok=True)
        res = sorted(best.values(), key=lambda r: r['DL'])
        loc = all_local_ranks()
        nan4 = (None, math.nan, math.nan, math.nan)
        import csv
        with open(os.path.join(a.out, 'global_local_final.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['rank', 'function', 'global_indices', 'comp', 'DL', 'negloglike_fit', 'codelen', 'aifeyn',
                        'all_local_rank', 'all_local_DL', 'all_local_negloglike', 'all_local_codelen'])
            for i, r in enumerate(res, 1):
                lr, ldl, lnll, lcl = loc.get((r['fn'], r['comp']), nan4)
                w.writerow([i, r['fn'], list(r['gi']), r['comp'], f"{r['DL']:.3f}", f"{r['chi2']:.4f}",
                            f"{r['codelen']:.3f}", f"{r['aifeyn']:.3f}", '' if lr is None else lr,
                            f"{ldl:.3f}", f"{lnll:.4f}", f"{lcl:.3f}"])
        from prettytable import PrettyTable
        pt = PrettyTable(['Rank', 'Function', 'Global', 'Comp', 'DL', '-logL (fit)', 'Codelen', 'Aifeyn',
                          'All-local rank', 'All-local DL', 'All-local -logL', 'All-local codelen'])
        for i, r in enumerate(res[:100], 1):
            lr, ldl, lnll, lcl = loc.get((r['fn'], r['comp']), nan4)
            pt.add_row([i, r['fn'], list(r['gi']), r['comp'], f"{r['DL']:.2f}", f"{r['chi2']:.2f}",
                        f"{r['codelen']:.2f}", f"{r['aifeyn']:.2f}", '-' if lr is None else lr,
                        f"{ldl:.2f}", f"{lnll:.2f}", f"{lcl:.2f}"])
        open(os.path.join(a.out, 'global_local_best100.txt'), 'w').write(str(pt) + '\n')
        print(f'{len(res)} candidates -> {a.out}/global_local_final.csv; all-local ESR best DL {esr_best_DL():.3f}')


if __name__ == '__main__':
    main()
