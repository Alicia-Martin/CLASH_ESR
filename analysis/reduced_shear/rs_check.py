"""Check an rs_sweep run against the sweep without ρ_s, r_s: python rs_check.py 'DIR/*.jsonl' [OTHER 'DIR2/*.jsonl' = heavier rerun]"""
import glob, json, math, sys
import numpy as np
ld = lambda p: {(r['comp'], r['idx']): r for f in glob.glob(p) for r in map(json.loads, open(f))}  # noqa: E731
A = ld(sys.argv[1]); R = list(A.values())
f = lambda v: np.array([np.inf if x is None else x for x in v], float)  # noqa: E731
print(len(R), 'functions; errors', sum('error' in r for r in R), {r['error'][:80] for r in R if 'error' in r})
sec = np.array([r['seconds'] for r in R]); print('seconds mean %.0f max %.0f; core-h %.0f' % (sec.mean(), sec.max(), sec.sum() / 3600))
from collections import Counter
print('added', Counter((r['k'], r.get('extra')) for r in R if 'k' in r).most_common(14))
fin = [r for r in R if math.isfinite(r['nll'])]; print('finite', len(fin))
if len(sys.argv) > 2:
    C = ld(sys.argv[2]); K = [q for q in A if q in C]
    d = np.array([A[q]['nll'] - C[q]['nll'] for q in K]); dl = np.array([C[q]['DL_full'] for q in K])
    d = np.where(np.isnan(d), 0, d)
    for lab, s in (('all', dl < np.inf), ('best 100 by DL_full', dl <= np.sort(dl)[min(99, len(dl) - 1)])):
        print(lab, s.sum(), 'light worse by >0.1/1/5:', [(d[s] > t).sum() for t in (.1, 1, 5)], 'heavy worse:', [(d[s] < -t).sum() for t in (.1, 1, 5)])
for key in ('DL_full', 'DL'):
    print('--', key)
    seen = []
    for r in sorted(fin, key=lambda r: r[key]):
        if all(abs(r['nll'] - v) > 0.02 for v in seen):
            seen.append(r['nll'])
            print(f"{r['fn'][:44]:44s} c{r['comp']} k{r['k']} +{r['extra']:2s} nll {r['nll']:6.1f} diag {r['codelen']:6.1f} full {r['codelen_full']:6.1f} "
                  f"aif {r['aifeyn']:5.1f} DL {r['DL']:6.1f} DLfull {r['DL_full']:6.1f}")
        if len(seen) == 12:
            break
