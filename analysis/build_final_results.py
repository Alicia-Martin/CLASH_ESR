"""Final CLASH results: ALL functions of the original cluster ESR runs (results_original_glamdring/final_N.dat,
comps 1-10, before any de-duplication), with every function that was re-run on the cluster at N=5000
(run_verify_clash.py) given its re-run DL, as checked by check_top300.py; then duplicates removed
ONCE, with the rule of convert_table_to_txt.py: sort by DL, drop a function whose -logL rounded
to 2 d.p. equals that of a better-placed function.

Re-runs (together they cover all 300 of the original top 300, plus 9 from ranks 300-1000):
  verify_top300            lib_top300
  verify_original_missing  lib_original_missing
  verify_top300_last8      lib_top300_last8
  verify_window_optimiser  lib_window_optimiser
A re-run function is matched to its row of final_N.dat through (comp, unique-equation index).
rank_original = its rank in results_original_glamdring/ranking_all_comps_dedup.csv (same -logL rule;
blank if it was a duplicate there).

DL_final / status:
  OK          passes the checks          -> DL_final = re-run ESR DL (N=5000)
  GRID/REPRO  fails the grid (|nll@20000 - nll@5000| > 0.1) or reproducibility check in >= 1 cluster
              -> DL_final = re-run ESR DL (N=5000), FLAGGED by the status; DL_rerun_20000 gives the
              value with -logL re-evaluated at N=20000 (ESR's params)
  DUPLICATE   ESR skipped it (its library equation is also at a lower comp of the same run): the
              function is in the table at the lower comp -> unranked
  SAME_NLL    its final -logL equals (2 d.p.) that of a better-placed function -> unranked
  COVERED     not re-run itself, but its original -logL equals (2 d.p.) that of a re-run function (a
              duplicate of it under the same rule) -> unranked; rerun_function names that function
  original    not re-run -> original cluster DL
Unranked rows are listed after the ranked ones.

  python build_final_results.py
Writes results_final/final_ranking_all_functions.{csv,txt} and results_final/best100_functions.{csv,txt}.
"""
import csv
import math
import os
import sys

import numpy as np
import pandas as pd
from prettytable import PrettyTable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen_window_original as swo  # noqa: E402  (lib_index)

R = f'{HERE}/results_original_glamdring'
D = f'{HERE}/verify_screen_glamdring'
OUT = f'{HERE}/results_final'
RUNS = {'verify_top300': 'lib_top300', 'verify_original_missing': 'lib_original_missing',
        'verify_top300_last8': 'lib_top300_last8', 'verify_window_optimiser': 'lib_window_optimiser',
        'verify_top300_nll_missing': 'lib_top300_nll_missing'}
TRASH = os.path.expanduser('~/.Trash')


def duplicates(lib):
    """(function, comp) of a library whose library equation is also a unique equation at a lower comp
    of the same library: ESR's test_all skips these ("Ignoring")."""
    lib = f'{HERE}/verify_glamdring/{lib}'
    uniq = {}
    for c in range(1, 11):
        p = f'{lib}/compl_{c}/unique_equations_{c}.txt'
        uniq[c] = set(open(p).read().splitlines()) if os.path.exists(p) else set()
    return {(r['function'], int(r['comp'])) for r in csv.DictReader(open(f'{lib}/selection.csv'))
            if any(r['library_string'] in uniq[c] for c in range(1, int(r['comp'])))}


def find(name):
    for d in (D, TRASH):
        if os.path.exists(f'{d}/{name}'):
            if d == TRASH:
                print(f'  WARNING: {name} read from the Trash -- restore it to verify_screen_glamdring/')
            return f'{d}/{name}'
    raise SystemExit(f'{name} not found')


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for c in range(1, 11):
        f = pd.read_csv(f'{R}/final_{c}.dat', sep=';', header=None, usecols=[1, 2, 3, 5, 6])
        f.columns = ['function', 'DL', 'negloglike', 'codelen', 'aifeyn']
        f['comp'] = c
        frames.append(f)
    base = pd.concat(frames, ignore_index=True)
    base = base[np.isfinite(base.DL)].reset_index(drop=True)
    row_key = {(f, c): i for i, (f, c) in enumerate(zip(base.function, base.comp))}
    orig = pd.read_csv(f'{R}/ranking_all_comps_dedup.csv')
    orig_rank = {(f, c): r for f, c, r in zip(orig.function, orig.comp, orig['rank'])}

    idx, fn_of = {}, {}
    for c in range(5, 11):
        idx[c] = swo.lib_index(c)[1]
        for s in pd.read_csv(f'{R}/final_{c}.dat', sep=';', header=None, usecols=[1])[1]:
            if idx[c].get(s) is not None:
                fn_of[(c, idx[c][s])] = s

    rerun = {}                       # base row -> chosen re-run record
    for run, lib in RUNS.items():
        if not any(os.path.exists(f'{d}/check_{run}.csv') for d in (D, TRASH)):
            print(f'{run}: not checked yet (no check_{run}.csv), skipped')
            continue
        sel = {(r['function'], int(r['comp'])): r for r in csv.DictReader(open(f'{HERE}/verify_glamdring/{lib}/selection.csv'))}
        chk = {(r['function'], int(r['comp'])): r for r in csv.DictReader(open(find(f'check_{run}.csv')))}
        ovn = {(r['function'], int(r['comp'])): r for r in csv.DictReader(open(find(f'old_vs_new_{run}.csv')))}
        dup = duplicates(lib)
        n = 0
        for (fn, c), s in sel.items():
            i = None
            for key in (fn, s['library_string']):
                u = idx[c].get(key)
                i = row_key.get((fn_of.get((c, u)), c)) if u is not None else None
                if i is not None:
                    break
            if i is None:
                print(f'  {run}: {fn} (comp {c}) not matched to final_{c}.dat')
                continue
            k, o = chk.get((fn, c)), ovn.get((fn, c), {})
            if (fn, c) in dup or k is None or not math.isfinite(float(k['DL_new'])):
                rec = dict(status='DUPLICATE', DL_final=math.nan)
            else:
                ok = k['passes'] == '1'
                st = 'OK' if ok else ('GRID' if int(k['n_grid']) else 'REPRO')
                rec = dict(status=st, DL_final=float(k['DL_new']))      # flagged rows keep the run's N=5000 DL
            rec.update(source=run, rerun_function=fn, rerun_library_string=s['library_string'], DL_rerun_5000=float(k['DL_new']) if k else math.nan,
                       DL_rerun_20000=float(k['DL_new_20000']) if k else math.nan,
                       n_clusters_grid=int(k['n_grid']) if k else '', n_clusters_repro=int(k['n_repro']) if k else '',
                       n_clusters_weak=int(k['n_weak']) if k else '',
                       codelen=float(o['codelen_new']) if o.get('codelen_new') else math.nan)
            prev = rerun.get(i)
            better = prev is None or (prev['status'] == 'DUPLICATE' and rec['status'] != 'DUPLICATE') or \
                (rec['status'] != 'DUPLICATE' and rec['DL_final'] < prev['DL_final'])
            if better:
                rerun[i] = rec
            n += 1
        print(f'{run}: {n} functions matched')

    rows = []
    for i, b in enumerate(base.itertuples()):
        o = dict(rank_original=orig_rank.get((b.function, b.comp), ''), comp=b.comp, function=b.function, DL_original=b.DL,
                 aifeyn=b.aifeyn, status='original', source='original', DL_final=b.DL,
                 rerun_function='', rerun_library_string='',
                 DL_rerun_5000='', DL_rerun_20000='', negloglike=b.negloglike, codelen=b.codelen,
                 n_clusters_grid='', n_clusters_repro='', n_clusters_weak='')
        if i in rerun:
            o.update(rerun[i])
            if math.isfinite(o['DL_final']) and math.isfinite(o['codelen']):
                o['negloglike'] = o['DL_final'] - o['codelen'] - b.aifeyn
            else:
                o['negloglike'] = math.nan
        rows.append(o)

    # -logL and codelen of a re-run function: summed from the re-run's ESR output files (the values inside
    # DL_final); aifeyn = DL_final - both (the aifeyn of the re-run library string, which can differ from the
    # table row's), so -logL is not derived from the table row's aifeyn.
    import rerun_nll_from_files as RN
    its = [(o['source'], o['comp'], o['rerun_function'], o['rerun_library_string']) for o in rows
           if o['source'] != 'original' and o['status'] != 'DUPLICATE' and math.isfinite(o['DL_final'])]
    got = RN.sums(its)
    for o in rows:
        k = (o['source'], o['comp'], o['rerun_function'], o['rerun_library_string'])
        if k in got:
            o['negloglike'], o['codelen'] = got[k][0], got[k][1]
            o['aifeyn'] = o['DL_final'] - got[k][0] - got[k][1]
    print(f'-logL/codelen of {len(got)} re-run functions read from their output files')

    # a function not re-run itself but with the same ORIGINAL -logL (2 d.p.) as a re-run function is a
    # duplicate of it (same fit, e.g. an a2 <-> 1/a2 rewrite): the re-run value replaces it
    covered = {round(base.negloglike[i], 2): base.function[i] for i in rerun if math.isfinite(base.negloglike[i])}
    for o, b in zip(rows, base.itertuples()):
        if o['source'] == 'original' and math.isfinite(b.negloglike) and round(b.negloglike, 2) in covered:
            o['status'] = 'COVERED'
            o['rerun_function'] = covered[round(b.negloglike, 2)]

    rows.sort(key=lambda o: (o['status'] in ('DUPLICATE', 'COVERED') or not math.isfinite(o['DL_final']),
                             o['DL_final'] if math.isfinite(o['DL_final']) else math.inf, o['comp']))
    seen, rank = {}, 0
    for o in rows:
        if o['status'] in ('DUPLICATE', 'COVERED') or not math.isfinite(o['DL_final']):
            o['rank_final'] = ''
            continue
        nll = o['negloglike']
        key = round(nll, 2) if math.isfinite(nll) else ('DL', round(o['DL_final'], 2))
        if key in seen:
            o['status'] = f"SAME_NLL as final #{seen[key]}"
            o['rank_final'] = ''
            continue
        seen[key] = rank
        o['rank_final'] = rank
        rank += 1
    rows.sort(key=lambda o: (o['rank_final'] == '', o['rank_final'] if o['rank_final'] != '' else 0))

    cols = ['rank_final', 'rank_original', 'comp', 'function', 'DL_final', 'DL_original', 'negloglike',
            'codelen', 'aifeyn', 'status', 'source', 'DL_rerun_5000', 'DL_rerun_20000',
            'n_clusters_grid', 'n_clusters_repro', 'n_clusters_weak', 'rerun_function', 'rerun_library_string']
    df =pd.DataFrame(rows)[cols]
    df.to_csv(f'{OUT}/final_ranking_all_functions.csv', index=False)
    ranked = df[df.rank_final != '']
    ranked.head(100).to_csv(f'{OUT}/best100_functions.csv', index=False)

    def pretty(d, path):
        pt = PrettyTable()
        pt.field_names = ['Rank', 'Function', 'DL', '-logL', 'Codelen', 'AIFeyn', 'comp',
                          'Orig rank', 'Orig DL', 'Status', 'Source']
        f2 = lambda v: f'{v:.2f}' if isinstance(v, float) and math.isfinite(v) else '--'  # noqa: E731
        for r in d.itertuples():
            pt.add_row([r.rank_final, r.function, f2(r.DL_final), f2(r.negloglike), f2(r.codelen), f2(r.aifeyn),
                        r.comp, r.rank_original, f2(r.DL_original), r.status, r.source])
        open(path, 'w').write(str(pt))

    pretty(ranked.head(100), f'{OUT}/best100_functions.txt')
    pretty(df, f'{OUT}/final_ranking_all_functions.txt')

    print(f'\n{len(df)} functions: {len(ranked)} ranked; status counts:')
    print(df.status.str.replace(r' as final #\d+', '', regex=True).value_counts().to_string())
    print('\ntop 30:')
    print(ranked.head(30)[['rank_final', 'rank_original', 'comp', 'DL_final', 'DL_original', 'status',
                            'function']].to_string(index=False))
    print(f'#99 DL {ranked.DL_final.iloc[99]:.2f};  original ranks in the best 100 that were not re-run: '
          f'{(ranked.head(100).source == "original").sum()}')
    print(f'-> {OUT}/')


if __name__ == '__main__':
    main()
