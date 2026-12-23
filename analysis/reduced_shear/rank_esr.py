"""CLASH reduced-shear ranking by the ESR rule, with the new-rule DL as a second column.

ESR rule (nllsel): each cluster's fit is the lowest -lnL, then scored. New rule (dlsel): the lowest -lnL + code length.
Forms are one function if their per-cluster ESR-rule -lnL differ by > 0.05 in at most 2 of 20 clusters, or if each form
reproduces the other's fitted density to 1e-6 (reparametrisations with different snapping). Each DL is the lowest over a
function's forms, so the two rules may use different forms; the form, -lnL, code length and complexity shown are the ESR rule's.
'prev' = rank and DL in ranking_no_grid_no_nested_pow.csv (no reduced shear, ESR rule): its top 50 as labelled, else the best
exact string match of any form.
    python rank_esr.py OUTDIR LABELS.csv PREV.csv OUT_PREFIX [NROWS]   -> OUT_PREFIX.csv, OUT_PREFIX.md
"""
import csv, glob, json, math, sys
import numpy as np
from scipy.optimize import least_squares

np.seterr(all='ignore')
out, labels, prevf, pre = sys.argv[1:5]
nrows = int(sys.argv[5]) if len(sys.argv) > 5 else 25
lab = {} if labels == '-' else {(int(r['comp']), int(r['idx'])): r['label'] for r in csv.DictReader(open(labels))}
prev = {int(r['rank']): r for r in csv.DictReader(open(prevf))}
byfn = {}
for h, r in prev.items():
    byfn.setdefault(r['function'].replace(' ', ''), h)
R = [json.loads(l) for f in sorted(glob.glob(f'{out}/*.jsonl')) for l in open(f)]
W = np.array([[c['nllsel']['nll'] for c in r['clusters'].values()] for r in R])
r_ = np.geomspace(0.02, 5, 40)


def lnrho(i, p):
    v = eval(R[i]['fn'], {'x': r_, 'pow': np.power, 'Abs': np.abs, **{f'a{j}': np.float64(q) for j, q in enumerate(p)}})
    return np.log(np.broadcast_to(np.asarray(v, float), r_.shape))


def fits(i):
    return [np.array(c['nllsel']['params'], float) for c in R[i]['clusters'].values() if c['nllsel']['params']]


def covers(i, j):
    """form i reproduces form j's density at the 3 of j's fits with no zero or extreme parameter"""
    P = sorted((p for p in fits(j) if np.all(p != 0)), key=lambda p: np.max(np.abs(np.log(np.abs(p)))))[:3]
    for p in P:
        t, ok = lnrho(j, p), False
        S = [q for q in fits(i) if np.all(q != 0)] or fits(i)
        S = S + [np.where(np.arange(len(q)) == m, 1 / q, q) for q in S for m in range(len(q)) if q[m] != 0]
        for s in S:
            s = np.where(s == 0, 1e-3, s)
            f = lambda u: np.nan_to_num(lnrho(i, s * u) - t, nan=1e3, posinf=1e3, neginf=-1e3)  # noqa: E731
            u = least_squares(f, np.ones(len(s)), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200).x
            if np.max(np.abs(f(u))) < 1e-6:
                ok = True
                break
        if not ok:
            return False
    return bool(P)


def same(i, j):
    d = np.abs(W[i] - W[j])
    if not np.all(np.isfinite(d)):
        return False
    return np.sum(d > 0.05) <= 2 or (R[i]['k'] == R[j]['k'] and np.median(d) < 0.05 and covers(i, j) and covers(j, i))


G = []
for i in sorted(range(len(R)), key=lambda i: R[i]['nllsel']['DL']):
    for g in G:
        if same(g[0], i):
            g.append(i)
            break
    else:
        G.append([i])
rows = []
for g in G:
    r = R[g[0]]
    d = min(g, key=lambda i: R[i]['dlsel']['DL'])
    H = sorted(int(l[5:]) for i in g if (l := lab.get((R[i]['comp'], R[i]['idx']), '')).startswith('prev#'))
    H = H or ([52] if any(R[i]['fn'] == 'a2*(a0/x + pow(Abs(a1),(-x)))' for i in g) else [])   # its (a0/x - |a1|^x)/a2, same function
    H = H or sorted(byfn[f] for i in g if (f := R[i]['fn'].replace(' ', '')) in byfn)
    rows.append(dict(function=r['fn'], comp=r['comp'], k=r['k'], DL_ESR=r['nllsel']['DL'], nll=r['nllsel']['nll'],
                     codelen=r['nllsel']['codelen'], aifeyn=r['aifeyn'], DL_new=R[d]['dlsel']['DL'], nll_new=R[d]['dlsel']['nll'],
                     codelen_new=R[d]['dlsel']['codelen'], aifeyn_new=R[d]['aifeyn'], function_new=R[d]['fn'], n_forms=len(g),
                     prev_rank=H[0] if H else '', prev_DL=float(prev[H[0]]['DL_final']) if H else '', prev_other_ranks=' '.join(map(str, H[1:])),
                     forms='; '.join(R[i]['fn'] for i in g)))
order = {id(r): i + 1 for i, r in enumerate(sorted(rows, key=lambda r: r['DL_new']))}
rows = [dict(rank_ESR=i + 1, rank_new=order[id(r)], **r) for i, r in enumerate(rows)]
with open(f'{pre}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: f'{v:.3f}' if isinstance(v, float) else v for k, v in r.items()} for r in rows)
esc = lambda s: s.replace('|', '\\|')  # noqa: E731
with open(f'{pre}.md', 'w') as f:
    f.write('| # | Function | Comp. | −ln L | Code length | Complexity | DL (ESR rule) | DL (new rule) | # (new) | Earlier # | Earlier DL (no RS) |\n'
            '|---|---|---|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        h = f"{r['prev_rank']}" + (f" ({r['prev_other_ranks'].replace(' ', ', ')})" if r['prev_other_ranks'] else '') if r['prev_rank'] else '–'
        f.write(f"| {r['rank_ESR']} | `{esc(r['function'])}` | {r['comp']} | {r['nll']:.1f} | {r['codelen']:.1f} | {r['aifeyn']:.1f} | "
                f"**{r['DL_ESR']:.1f}** | {r['DL_new']:.1f} | {r['rank_new']} | {h} | {r['prev_DL'] and format(r['prev_DL'], '.1f') or '–'} |\n")
print(len(R), 'forms ->', len(rows), 'functions')
print(''.join(open(f'{pre}.md').readlines()[:nrows + 2]))
