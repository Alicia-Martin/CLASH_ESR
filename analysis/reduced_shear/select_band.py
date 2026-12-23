"""Select a band of screened functions for the tier-2 refit, by tier-1 DL.

Functions with a pow nested inside a pow are dropped (paper rule). With --no-const, functions whose density has an
additive constant term are dropped too (HSC rule 2; paper_rankings.has_const). Repeats are kept.
Writes "comp idx" lines for screen ranks [--lo, --hi) and prints the DL range of the band.

    python select_band.py --screen 'tier1/c*_rs/*.jsonl' --lo 0 --hi 500 --out band_rs_0000.txt [--no-const]
Run with cwd = analysis/ (for paper_rankings / build_combined_global_local).
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--screen', required=True, nargs='+', help='glob(s) of tier-1 jsonl')
ap.add_argument('--lo', type=int, default=0)
ap.add_argument('--hi', type=int, required=True)
ap.add_argument('--no-const', action='store_true')
ap.add_argument('--exclude', nargs='*', default=[], help='"comp idx" files already refitted')
ap.add_argument('--out', required=True)
a = ap.parse_args()

from build_combined_global_local import nested_pow
rows = {}
for g in a.screen:
    for f in sorted(glob.glob(g)):
        for l in open(f):
            r = json.loads(l)
            key = (r['comp'], r['idx'])
            if key not in rows or r['DL'] < rows[key]['DL']:   # several screens of one function: keep the best
                rows[key] = r
skip = {tuple(map(int, l.split())) for f in a.exclude for l in open(f) if l.strip()}
order = sorted((r for r in rows.values() if np.isfinite(r['DL']) and not nested_pow(r['fn'])), key=lambda r: r['DL'])
if a.no_const:
    from paper_rankings import has_const
    keep = []
    for r in order:
        if len(keep) >= a.hi:
            break
        if has_const(r['fn']) is False:   # None (sympy timeout) is dropped too, and reported
            keep.append(r)
        elif has_const(r['fn']) is None:
            print('has_const timed out:', r['comp'], r['idx'], r['fn'])
    order = keep
band = [r for r in order[a.lo:a.hi] if (r['comp'], r['idx']) not in skip]
with open(a.out, 'w') as f:
    for r in band:
        f.write(f"{r['comp']} {r['idx']}\n")
print(f'{len(order)} ranked; band [{a.lo}, {a.hi}): {len(band)} functions, screen DL '
      f'{band[0]["DL"]:.2f} .. {band[-1]["DL"]:.2f}' if band else 'empty band')
