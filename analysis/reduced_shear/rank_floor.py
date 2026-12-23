"""CLASH reduced-shear ranking by the full-Hessian code length with a minimum of log 2 per independent direction (flrsel of det_score.py).

Groups, earlier ranks and the old diagonal-rule DL come from a rank_esr.py table. A function's value is the lowest over its equivalent forms.
DL: lowest -lnL per cluster, then scored (ESR's selection). DL_min: lowest -lnL + code length per cluster. DL_ESR021: ESR v0.2.1 as published.
κ0 marks a density that tends to a non-zero constant at large r (uniform sheet), judged from the fits at 10-1000 Mpc.
    python rank_floor.py GROUPS.csv OUT_PREFIX NROWS DETDIR [DETDIR ...]   -> OUT_PREFIX.csv, OUT_PREFIX.md
"""
import csv, glob, json, os, sys
import numpy as np
np.seterr(all='ignore')
groups, pre, nrows = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = {}  # the same expression can occur at several complexities: keep every record
for d in sys.argv[4:]:
    for f in glob.glob(f'{d}/*.jsonl'):
        for r in map(json.loads, open(f)):
            R.setdefault(r['fn'], []).append(r)


def flat(r):
    """clusters whose fitted density has a slope shallower than -0.05 between 100 and 1000 Mpc"""
    n = 0
    for c in r['clusters'].values():
        x = np.array([1e2, 1e3])
        v = eval(r['fn'], {'x': x, 'pow': np.power, 'Abs': np.abs, **{f'a{i}': np.float64(p) for i, p in enumerate(c['flrsel']['params'] or [])}})
        v = np.abs(np.broadcast_to(np.asarray(v, float), 2))
        n += bool(v[1] > 0 and np.log10(v[1] / v[0]) > -0.05)
    return n


rows = []
G = []
for q in csv.DictReader(open(groups)):  # groups that share an expression (fits of its duplicates differ) are one function
    q['forms'] = list(dict.fromkeys(q['forms'].split('; ')))
    for g in [g for g in G if set(g['forms']) & set(q['forms'])]:
        G.remove(g)
        q['forms'] = list(dict.fromkeys(g['forms'] + q['forms']))
        q['DL_ESR'] = min(g['DL_ESR'], q['DL_ESR'], key=float)
        if g['prev_rank'] and (not q['prev_rank'] or int(g['prev_rank']) < int(q['prev_rank'])):
            q['prev_rank'], q['prev_DL'] = g['prev_rank'], g['prev_DL']
    G.append(q)
for q in G:
    F = [r for f in q['forms'] for r in R.get(f, [])]
    if not F:
        continue
    b = {s: min(F, key=lambda r: r[s]['DL']) for s in ('flrsel', 'flrmin', 'detsel')}
    r = b['flrsel']
    C = [c['flrsel'] for c in r['clusters'].values()]
    rows.append(dict(function=r['fn'], comp=r['comp'], k=r['k'], nll=r['flrsel']['nll'], codelen=r['flrsel']['codelen'], aifeyn=r['aifeyn'],
                     DL=r['flrsel']['DL'], DL_min=b['flrmin']['flrmin']['DL'], DL_diag=float(q['DL_ESR']), DL_ESR021=b['detsel']['detsel']['DL'],
                     prev_rank=q['prev_rank'], prev_DL=q['prev_DL'], snapped=sum(c['status'] == 'snapped' for c in C),
                     invalid=sum(not np.isfinite(c['total']) for c in C), kappa0=flat(r), n_forms=len(F),
                     spread=max(f['flrsel']['DL'] for f in F) - r['flrsel']['DL'], forms='; '.join(q['forms'])))
rows.sort(key=lambda r: r['DL'])
for s, t in (('DL_min', 'n_min'), ('DL_diag', 'n_diag'), ('DL_ESR021', 'n_ESR021')):
    for i, r in enumerate(sorted(rows, key=lambda r: r[s])):
        r[t] = i + 1
rows = [dict(rank=i + 1, **r) for i, r in enumerate(rows)]
with open(f'{pre}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: f'{v:.3f}' if isinstance(v, float) else v for k, v in r.items()} for r in rows)
esc = lambda s: s.replace('|', '\\|')  # noqa: E731
with open(f'{pre}.md', 'w') as f:
    f.write('| # | Function | Comp. | −ln L | Code length | Complexity | DL | DL, lowest total (#) | DL, old diagonal rule (#) | DL, ESR v0.2.1 (#) | κ0 | Earlier # | Earlier DL (no RS) |\n'
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write(f"| {r['rank']} | `{esc(r['function'])}` | {r['comp']} | {r['nll']:.1f} | {r['codelen']:.1f} | {r['aifeyn']:.1f} | **{r['DL']:.1f}** | "
                f"{r['DL_min']:.1f} ({r['n_min']}) | {r['DL_diag']:.1f} ({r['n_diag']}) | {r['DL_ESR021']:.1f} ({r['n_ESR021']}) | {r['kappa0'] or '–'} | {r['prev_rank'] or '–'} | "
                f"{r['prev_DL'] or '–'} |\n")
print(sum(map(len, R.values())), 'forms,', len(rows), 'functions; invalid', sum(r['invalid'] > 0 for r in rows))
print(f"{'#':>3s} {'function':38s} {'nll':>6s} {'cl':>5s} {'DL':>6s} | {'min':>11s} {'diag':>11s} {'ESR021':>11s} | prev snap bad κ0 forms spread")
for r in rows[:nrows]:
    print(f"{r['rank']:3d} {r['function']:38s} {r['nll']:6.1f} {r['codelen']:5.1f} {r['DL']:6.1f} | {r['DL_min']:6.1f} ({r['n_min']:2d}) {r['DL_diag']:6.1f} ({r['n_diag']:2d}) "
          f"{r['DL_ESR021']:6.1f} ({r['n_ESR021']:2d}) | {r['prev_rank'] or '-':>4s} {r['snapped']:3d} {r['invalid']:3d} {r['kappa0']:2d} {r['n_forms']:3d} {r['spread']:6.1f}")
