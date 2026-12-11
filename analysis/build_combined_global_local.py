"""Combined CLASH ranking: the final all-local table (results_final/final_ranking_all_functions.csv, ranked
rows only) + the converged global/local fits (global_local_fits/final/global_local_final.csv), ranked
together by DL. Duplicates removed with the usual rule WITHIN each type: sort by DL, drop a global/local row
whose -logL (2 d.p.) equals that of a better-placed global/local row (e.g. a2^x vs a2^(-x) rewrites of the
same fit); the all-local table is already de-duplicated. Across types an equal -logL is a coincidence (a
global/local fit is never the same fit as an all-local one), so nothing is dropped for it.

Four versions: all; _no_nested_pow; _no_grid (all-local functions flagged GRID/REPRO by the re-run checks, and
global/local fits of a form whose all-local fit is flagged, removed); _no_grid_no_nested_pow. trust_by_depth.csv:
how many of the top N are re-run and passed / flagged / not re-run.

Nested pow: functions (a pow(...) call with another pow(...)
anywhere inside its arguments, base or exponent, e.g. pow(Abs(a0),pow(Abs(a1),x)), pow(Abs(x + pow(..)),a2)).

  python build_combined_global_local.py
Writes results_final/combined_global_local/combined_ranking{,_no_nested_pow,_no_grid,_no_grid_no_nested_pow}.{csv,txt},
best100_combined{...}.txt and trust_by_depth.csv
"""
import math
import os

import pandas as pd
from prettytable import PrettyTable

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{HERE}/results_final/combined_global_local'


def pow_calls(s):
    """(start, end) of the argument string of every pow(...) call."""
    out, i = [], 0
    while (i := s.find('pow(', i)) >= 0:
        j, depth = i + 4, 1
        while depth:
            depth += {'(': 1, ')': -1}.get(s[j], 0)
            j += 1
        out.append((i + 4, j - 1))
        i += 4
    return out


def nested_pow(s):
    return any('pow(' in s[a:b] for a, b in pow_calls(s))


def main():
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(f'{HERE}/results_final/final_ranking_all_functions.csv')
    t = t[t.rank_final.notna()]
    loc = pd.DataFrame(dict(type='all-local', function=t.function, global_indices='', comp=t.comp, DL=t.DL_final,
                            negloglike=t.negloglike, codelen=t.codelen, aifeyn=t.aifeyn, status=t.status,
                            source=t.source, rank_all_local=t.rank_final.astype(int), DL_all_local=t.DL_final))
    # all-local rank of the same function (table spelling or re-run spelling)
    al = {}
    for f, rf, c, r, d, st in zip(t.function, t.rerun_function, t.comp, t.rank_final, t.DL_final, t.status):
        for k in (f, rf):
            if isinstance(k, str) and k:
                al.setdefault((k, int(c)), (int(r), d, st))
                al.setdefault((k, None), (int(r), d, st))     # same function at another comp (same fit)

    g = pd.read_csv(f'{HERE}/global_local_fits/final/global_local_final.csv')
    m = [al.get((f, int(c)), al.get((f, None), ('', math.nan, ''))) for f, c in zip(g.function, g.comp)]
    glo = pd.DataFrame(dict(type='global/local', function=g.function, global_indices=g.global_indices, comp=g.comp,
                            DL=g.DL, negloglike=g.negloglike_fit, codelen=g.codelen, aifeyn=g.aifeyn,
                            status='global/local', source='global_local_fits/final',
                            rank_all_local=[x[0] for x in m], DL_all_local=[x[1] for x in m],
                            status_all_local=[x[2] for x in m]))
    loc['status_all_local'] = loc.status

    df = pd.concat([loc, glo], ignore_index=True).sort_values(['DL', 'comp'], kind='stable').reset_index(drop=True)
    df['nested_pow'] = df.function.map(nested_pow)
    # still looks like a grid artefact: an all-local function flagged GRID/REPRO by the re-run checks
    # (N=20000 / reproducibility), or a global/local fit of a form whose all-local fit is flagged (the
    # global/local fits had no N=20000 check of their own). 'checked' = the all-local form was re-run.
    df['grid_flag'] = df.status_all_local.isin(['GRID', 'REPRO'])
    df['checked'] = df.status_all_local.isin(['OK', 'GRID', 'REPRO'])

    def rank(d):
        d = d.copy()
        seen, ranks, dup = {}, [], []
        for i, (ty, nll, dl) in enumerate(zip(d.type, d.negloglike, d.DL)):
            key = (ty, round(nll, 2) if math.isfinite(nll) else ('DL', round(dl, 2)))
            if key in seen:
                ranks.append(''); dup.append(seen[key])
            else:
                seen[key] = sum(r != '' for r in ranks); ranks.append(seen[key]); dup.append('')
        d.insert(0, 'rank', ranks)
        d['same_nll_as_rank'] = dup
        return d[d['rank'] != ''].drop(columns='same_nll_as_rank'), d[d['rank'] == '']

    def pretty(d, path):
        pt = PrettyTable(['Rank', 'Type', 'Function', 'Global', 'Comp', 'DL', '-logL', 'Codelen', 'AIFeyn',
                          'Status', 'All-local rank', 'All-local DL'])
        f2 = lambda v: f'{v:.2f}' if isinstance(v, float) and math.isfinite(v) else '--'  # noqa: E731
        for r in d.itertuples():
            pt.add_row([r.rank, r.type, r.function, r.global_indices, r.comp, f2(r.DL), f2(r.negloglike),
                        f2(r.codelen), f2(r.aifeyn), r.status, r.rank_all_local, f2(r.DL_all_local)])
        open(path, 'w').write(str(pt) + '\n')

    trust = []
    for suf, d in (('', df), ('_no_nested_pow', df[~df.nested_pow]), ('_no_grid', df[~df.grid_flag]),
                   ('_no_grid_no_nested_pow', df[~df.grid_flag & ~df.nested_pow])):
        ranked, dropped = rank(d)
        ranked.to_csv(f'{OUT}/combined_ranking{suf}.csv', index=False)
        pretty(ranked, f'{OUT}/combined_ranking{suf}.txt')
        pretty(ranked.head(100), f'{OUT}/best100_combined{suf}.txt')
        top = ranked.head(100)
        print(f'\n{suf or "all"}: {len(ranked)} ranked ({(ranked.type == "global/local").sum()} global/local; '
              f'{len(dropped)} same -logL dropped: {(dropped.type == "global/local").sum()} global/local); '
              f'best 100: {(top.type == "global/local").sum()} global/local, {(top.status == "GRID").sum()} GRID')
        print(top.head(15)[['rank', 'type', 'DL', 'global_indices', 'comp', 'status', 'function']].to_string(index=False))
        for n in (50, 100, 150, 200, 300):
            h = ranked.head(n)
            trust.append(dict(version=suf.strip('_') or 'all', top=n, DL_last=round(h.DL.iloc[-1], 2),
                              all_local_rerun_OK=int(((h.type == 'all-local') & (h.status == 'OK')).sum()),
                              all_local_GRID_REPRO=int(((h.type == 'all-local') & h.status.isin(['GRID', 'REPRO'])).sum()),
                              all_local_not_rerun=int(((h.type == 'all-local') & (h.status == 'original')).sum()),
                              global_local_form_checked=int(((h.type == 'global/local') & h.checked).sum()),
                              global_local_form_unchecked=int(((h.type == 'global/local') & ~h.checked).sum())))
    tr = pd.DataFrame(trust)
    tr.to_csv(f'{OUT}/trust_by_depth.csv', index=False)
    print('\n' + tr.to_string(index=False))
    print(f'\nnested pow: {df.nested_pow.sum()} of {len(df)} rows removed '
          f'({df[df.type == "global/local"].nested_pow.sum()} of {len(glo)} global/local)')
    print(f'-> {OUT}/')


if __name__ == '__main__':
    main()
