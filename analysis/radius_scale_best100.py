"""Radius-scale check (CLASH_SPARC/check_radius_scale.py, same test) for the final HSC/SPARC list
results_final/best100_hsc_sparc.csv -> results_final/best100_hsc_sparc_radius_scale.tsv"""
import csv, os, sys
import numpy as np, sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'CLASH_SPARC'))
from check_radius_scale import scale_residual, LOCALS, TOL  # noqa: E402

rng = np.random.default_rng(1)
rows = list(csv.DictReader(open(f'{HERE}/results_final/best100_hsc_sparc.csv')))
out = f'{HERE}/results_final/best100_hsc_sparc_radius_scale.tsv'
yes = []
with open(out, 'w') as fo:
    fo.write('rank\tcomp\tnparam\tresidual\thas_scale\tfunction\n')
    for r in rows:
        n, res = scale_residual(sp.sympify(r['function'], locals=LOCALS), rng)
        ok = res < TOL
        if ok: yes.append(int(r['rank']))
        fo.write(f"{r['rank']}\t{r['comp']}\t{n}\t{res:.1e}\t{'YES' if ok else 'no'}\t{r['function']}\n")
print(f'{len(yes)}/{len(rows)} have a free radius scale -> {out}')
print('YES ranks:', yes)
