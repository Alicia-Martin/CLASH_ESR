"""ESR function library with the standard profiles, for the same cluster verify run as the top-300
re-runs (run_verify_clash.py, N=5000, sqrt grid), so that the profiles' DL is on exactly the footing of the
final table.

Profiles (strings and complexities of the converged overnight fits; aifeyn = the ESR library convention,
results_sqrt_grid/reoptimised/profile_aifeyn.csv, the values used on the Pareto plot):
  comp 8  Einasto  a0*exp(a1 * x**a2)            (exp is not in the basis: aifeyn of its minimal tree)
  comp 9  NFW      a0/(pow(Abs(a1) + x,2)*x)
  comp 9  gNFW     a0/(pow(Abs(a1) + x,a2)*x)
  comp 9  pISO     a0/(1 + (x/a1)**2)
Isothermal (a0/x**2) is not needed: it is in the final table (re-run, OK).

Files per compl_N, as make_clash_best_library.py writes them (what ESR reads: unique_equations,
all_equations, matches, inv_subs, aifeyn; trees/logconst for completeness): one row per profile,
matches = its own index, inv_subs empty (identity).

  python make_profiles_library.py      -> verify_glamdring/lib_profiles/
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = f'{HERE}/verify_glamdring/lib_profiles'

PROFILES = [  # name, comp, string, tree (prefix, ESR labels; as profile_aifeyn.py)
    ('Einasto', 8, 'a0*exp(a1 * x**a2)', ['*', 'a0', 'exp', '*', 'a1', 'pow', 'x', 'a2']),
    ('NFW', 9, 'a0/(pow(Abs(a1) + x,2)*x)', ['/', '/', 'a0', 'x', 'pow', '+', 'a1', 'x', '2']),
    ('gNFW', 9, 'a0/(pow(Abs(a1) + x,a2)*x)', ['/', '/', 'a0', 'x', 'pow', '+', 'a1', 'x', 'a2']),
    ('pISO', 9, 'a0/(1 + (x/a1)**2)', ['/', 'a0', '+', '1', 'pow', '/', 'x', 'a1', '2']),
]


def main():
    ay = {r['profile']: (float(r['aifeyn_esr']), int(r['complexity_esr']))
          for r in csv.DictReader(open(f'{HERE}/results_sqrt_grid/reoptimised/profile_aifeyn.csv'))}
    import esr_lite
    xs = np.geomspace(0.05, 5, 7)
    for name, comp, s, _ in PROFILES:
        assert ay[name][1] == comp, (name, ay[name], comp)
        eq, k = esr_lite.get_eq_numpy(s)          # the sympify path of WLLikelihood (physicalize=False)
        v = np.asarray(eq(xs, *([1.3, 0.4, 1.1][:k])))
        assert np.all(np.isfinite(v)), (name, v)
        print(f'  {name:8s} comp {comp}  k={k}  aifeyn {ay[name][0]:.4f}  parses, finite: {s}')

    for c in range(1, 11):
        d = f'{OUT}/compl_{c}'
        os.makedirs(d, exist_ok=True)
        rows = [p for p in PROFILES if p[1] == c]
        files = {'unique_equations': [p[2] for p in rows], 'all_equations': [p[2] for p in rows],
                 'matches': [f'{float(i):.18e}' for i in range(len(rows))],
                 'inv_subs': ['' for _ in rows],
                 'aifeyn': [repr(ay[p[0]][0]) for p in rows],
                 'logconst': [f'{0.0:.18e}' for _ in rows],
                 'trees': ['[' + ' '.join(f"'{t}'" for t in p[3]) + ']' for p in rows]}
        for f, lines in files.items():
            with open(f'{d}/{f}_{c}.txt', 'w') as fh:
                fh.write(''.join(l + '\n' for l in lines))
    with open(f'{OUT}/selection.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['rank', 'function', 'comp', 'DL_CLASH', 'library_string', 'matched_by', 'profile'])
        for i, (name, comp, s, _) in enumerate(PROFILES):
            w.writerow([i, s, comp, 'nan', s, 'profile', name])
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
