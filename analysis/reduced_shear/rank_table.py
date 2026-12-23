"""rank_floor.py table -> the short table in results_final/reduced_shear: python rank_table.py FLOOR.csv OUT.csv"""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
rows.sort(key=lambda r: (float(r['DL']), float(r['DL_diag'])))
ok = sum(float(r['DL']) < float('inf') for r in rows)
old = {id(r): i + 1 for i, r in enumerate(sorted(rows, key=lambda r: float(r['DL_diag'])))}
f = lambda v: v if float(v) < float('inf') else ''  # noqa: E731
with open(sys.argv[2], 'w', newline='') as o:
    w = csv.writer(o)
    w.writerow('rank,function,complexity,n_params,DL,negloglike,codelen,aifeyn,DL_old_rule,rank_old_rule,alicia_rank,alicia_DL'.split(','))
    for i, r in enumerate(rows):
        g = float(r['DL']) < float('inf')
        w.writerow([i + 1 if g else '', r['function'], r['comp'], r['k'], f(r['DL']), r['nll'] if g else '', r['codelen'] if g else '', r['aifeyn'],
                    r['DL_diag'], old[id(r)], r['prev_rank'], r['prev_DL']])
print(len(rows), 'functions,', len(rows) - ok, 'without a score')
