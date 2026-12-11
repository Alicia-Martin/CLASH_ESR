"""Function library restricted to the BEST CLASH functions, for running them on HSC and SPARC
(same layout as HSC-CLASH/HSC_CLASH/HSC_CLASH_best_100_funcs_each_funcs/compl_N/, which the
ESR pipelines read as a function library: --fn-library-dir for SPARC's run_fit.py).

Selection: the top --n distinct fits of the FINAL CLASH table (all_functions_dedup.csv:
re-optimised and verified, duplicates removed), each at the complexity it is listed at there.
For every complexity N, from the full library (--lib, compl_N/):
  unique_equations_N.txt   only the selected functions (matched by exact string; else found in all_equations_N
                           and mapped through matches_N, as the tables record the fitted
                           variant; else by
                           mixture_global._canon, the SymPy canonical form)
  all_equations_N.txt, aifeyn_N.txt, trees_N.txt, inv_subs_N.txt, logconst_N.txt
                           every generated variant row whose `matches` points to a selected
                           function (these files are row-aligned in the library)
  matches_N.txt            re-indexed into the new unique_equations_N.txt
  best_CLASH_compN.txt     the selected functions as written in the CLASH table
--min-per-comp K (default 2): a complexity with fewer than K selected functions gets the next-best
functions of that complexity added, because ESR's test_all_Fisher/match read the per-function
files with np.loadtxt and fail on a single row (1-D array).
Writes selection.csv (rank, function, comp, DL, matched library string, how matched) and
lists any function that could not be found.
Usage: python make_clash_best_library.py --n 100 --lib <.../CLASH_funcs> --out <dir>
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROW_FILES = ['all_equations', 'aifeyn', 'trees', 'inv_subs', 'logconst']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--lib', required=True, help='full library folder containing compl_5 ... compl_10')
    ap.add_argument('--out', required=True)
    ap.add_argument('--table', default=os.path.join(HERE, 'results_sqrt_grid', 'reoptimised', 'all_functions_dedup.csv'))
    ap.add_argument('--min-per-comp', type=int, default=2)
    a = ap.parse_args()
    allrows = [r for r in csv.DictReader(open(a.table)) if math.isfinite(float(r['DL']))]
    rows = allrows[:a.n]
    for comp in sorted({int(r['comp']) for r in rows}):
        have = sum(int(r['comp']) == comp for r in rows)
        extra = [r for r in allrows[a.n:] if int(r['comp']) == comp][:max(0, a.min_per_comp - have)]
        for r in extra:
            print(f'comp {comp}: adding rank {r["rank"]} {r["function"]} (only {have} in the top {a.n})')
        rows += extra
    by_comp = {}
    for r in rows:
        by_comp.setdefault(int(r['comp']), []).append(r)
    os.makedirs(a.out, exist_ok=True)
    import mixture_global as mg
    sel_out, missing = [], []
    for comp in sorted(by_comp):
        src = os.path.join(a.lib, f'compl_{comp}')
        dst = os.path.join(a.out, f'compl_{comp}')
        os.makedirs(dst, exist_ok=True)
        uniq = [l.rstrip('\n') for l in open(os.path.join(src, f'unique_equations_{comp}.txt'))]
        exact = {}
        for i, u in enumerate(uniq):
            exact.setdefault(u.strip(), i)
        chosen = []                                   # (unique index, table row, how)
        need_canon = []
        rest = []
        for r in by_comp[comp]:
            fn = r['function'].strip()
            if fn in exact:
                chosen.append((exact[fn], r, 'exact'))
            else:
                rest.append(r)
        matches = [l for l in open(os.path.join(src, f'matches_{comp}.txt'))]
        if rest:
            # the tables record the generated VARIANT that was fitted, which can be spelled
            # differently from its unique_equations entry: find it in all_equations -> matches
            want = {r['function'].strip(): r for r in rest}
            hit = {}
            with open(os.path.join(src, f'all_equations_{comp}.txt')) as fa:
                for i, line in enumerate(fa):
                    t = line.strip()
                    if t in want and t not in hit:
                        hit[t] = i
                        if len(hit) == len(want):
                            break
            for t, r in want.items():
                if t in hit:
                    chosen.append((int(float(matches[hit[t]])), r, 'all_equations->matches'))
                else:
                    need_canon.append(r)
        if need_canon:
            keys = {mg._canon(r['function']): r for r in need_canon}
            found = {}
            for i, u in enumerate(uniq):
                k = mg._canon(u.strip())
                if k in keys and k not in found:
                    found[k] = i
                    if len(found) == len(keys):
                        break
            for k, r in keys.items():
                if k in found:
                    chosen.append((found[k], r, 'canonical'))
                else:
                    missing.append((comp, r['function']))
        chosen = sorted({c[0]: c for c in chosen}.values(), key=lambda c: c[0])
        new_index = {u_i: j for j, (u_i, _, _) in enumerate(chosen)}
        # row-aligned files: keep rows whose match is selected
        keep = [i for i, m in enumerate(matches) if int(float(m)) in new_index]
        keep_set = set(keep)
        for name in ROW_FILES:
            fp = os.path.join(src, f'{name}_{comp}.txt')
            if not os.path.exists(fp):
                continue
            with open(fp) as fin, open(os.path.join(dst, f'{name}_{comp}.txt'), 'w') as fout:
                for i, line in enumerate(fin):
                    if i in keep_set:
                        fout.write(line)
        with open(os.path.join(dst, f'matches_{comp}.txt'), 'w') as f:
            for i in keep:
                f.write(f'{float(new_index[int(float(matches[i]))]):.18e}\n')
        with open(os.path.join(dst, f'unique_equations_{comp}.txt'), 'w') as f:
            for u_i, _, _ in chosen:
                f.write(uniq[u_i] + '\n')
        with open(os.path.join(dst, f'best_CLASH_comp{comp}.txt'), 'w') as f:
            for _, r, _ in chosen:
                f.write(r['function'] + '\n')
        for u_i, r, how in chosen:
            sel_out.append([r['rank'], r['function'], comp, r['DL'], uniq[u_i], how])
        print(f'comp {comp}: {len(by_comp[comp])} selected, {len(chosen)} found in the library, '
              f'{len(keep)} generated variants kept', flush=True)
    # the pipelines build previous_eqns_N from unique_equations of EVERY lower complexity
    # (test_all.py), so complexities with no selected function need an (empty) file
    for comp in range(1, max(by_comp) + 1):
        d = os.path.join(a.out, f'compl_{comp}')
        if not os.path.exists(os.path.join(d, f'unique_equations_{comp}.txt')):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, f'unique_equations_{comp}.txt'), 'w').close()
    with open(os.path.join(a.out, 'selection.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'function', 'comp', 'DL_CLASH', 'library_string', 'matched_by'])
        w.writerows(sorted(sel_out, key=lambda r: int(r[0])))
    print(f'{len(sel_out)}/{len(rows)} functions -> {a.out}')
    for comp, fn in missing:
        print(f'  NOT FOUND in compl_{comp}: {fn}')


if __name__ == '__main__':
    main()
