"""Autonomous re-optimisation of the CLASH sqrt-grid ESR results + standard profiles.

Stages (each resumable -- rerunning skips finished work; tables rewritten after each):
  B1        global top 100 by reported DL (pass 1 reused from reopt_top/reopt.jsonl)
  PROFILES  the 8 standard profiles (common_profiles/all_profiles_best.txt), refit on
            the fixed-cosmo data with a very large start budget
  PERCOMP   top 10 per complexity (1-10) not already done -> Pareto front; extended by
            10 more for a complexity whenever a function ranked >= 5th there (by
            reported DL) ends up in that complexity's top 3 after re-optimisation
  B2, B3..  next 100 global, repeated while any function of the latest batch lands in
            the overall top 50 (max MAX_BATCHES)

Per function ("converge"): pass 1 = reopt_top.work (stored params + jitter + random
starts, BFGS @1000 -> BFGS @5000, pinned-zero sub-models, NM polish, valid @20000);
pass i>1 = same, warm-started from the per-cluster best so far, fresh seed, more random
starts. Per cluster the best (lowest nll@5000) over all passes is kept. A function is
converged when a pass improves its total nll by < TOL (after >= MIN_PASSES passes).
Then codelen_lite.best_description per cluster (Fisher at the final point; every
pinned-zero subset with/without refit; min nll+codelen), then an adaptive-quadrature
check (overnight_quad.py, separate Python with quadax).

DL_final = sum_clusters(nll@5000 + codelen) + ayfeyn.   Ranking key DL_rank = DL_final
if quad agrees (OK), else the quad-based DL (GRID-ART, an upper bound), inf if INVALID.

Outputs in results_sqrt_grid/overnight/:  tables/best50.csv, tables/convergence.csv,
tables/all_functions.csv, tables/profiles.csv, tables/pareto.csv, tables/README.md,
plus progress.log and per-stage jsonl files.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'

import csv
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time

CLASH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CLASH)
import reopt_top  # noqa: E402

RESULTS = f'{CLASH}/results_sqrt_grid'
# Working files live outside synced folders; the finished tables are copied to MIRROR.
OUT = os.environ.get('OVERNIGHT_OUT', os.path.expanduser('~/clash_overnight'))
TABLES = f'{OUT}/tables'
MIRROR = os.environ.get('OVERNIGHT_MIRROR', f'{RESULTS}/overnight/tables')
PY_QUAD = os.environ.get('PY_QUAD', 'python3')   # a python with quadax
PROFILES_FILE = os.environ.get('CLASH_PROFILES_FILE', f'{CLASH}/common_profiles/all_profiles_best.txt')
WORKERS = 7
TOL = 0.05
MIN_PASSES, MAX_PASSES = 2, 5
MAX_BATCHES = int(os.environ.get('OVERNIGHT_MAX_BATCHES', 8))   # paper: 3 (B1-B3)
PERCOMP_N, PERCOMP_MAX_EXT = 10, 4
COMPS = list(range(1, 11))
B1_N, B1_PASS1 = 100, os.environ.get('OVERNIGHT_B1_PASS1', f'{RESULTS}/reopt_top/reopt.jsonl')
PROFILE_KW = dict(base_random=100, step=50, tol=0.01, min_passes=3, max_passes=5)
TEST = os.environ.get('OVERNIGHT_TEST')   # smoke test: tiny budgets, output dir = $OVERNIGHT_TEST
if TEST:
    OUT, TABLES = TEST, f'{TEST}/tables'
    B1_N, B1_PASS1 = 2, os.environ.get('OVERNIGHT_TEST_PASS1')
    PROFILE_KW = dict(base_random=3, step=1, tol=0.01, min_passes=2, max_passes=2)
    PERCOMP_N, PERCOMP_MAX_EXT, MAX_BATCHES, COMPS_PERCOMP = 1, 0, 1, [1]
    STAGE_KW, WORKERS = dict(base_random=3, step=1, max_passes=2), 2
else:
    COMPS_PERCOMP, STAGE_KW = COMPS, {}


def log(msg):
    line = f'{time.strftime("%m-%d %H:%M:%S")}  {msg}'
    print(line, flush=True)
    with open(f'{OUT}/progress.log', 'a') as f:
        f.write(line + '\n')


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def append_jsonl(path, obj):
    with open(path, 'a') as f:
        f.write(json.dumps(obj) + '\n')


_LIKS = None


def liks():
    global _LIKS
    if _LIKS is None:
        import numpy as np
        import esr_lite
        names = open(f'{CLASH}/cluster_names.txt').read().splitlines()
        _LIKS = [tuple(np.asarray(a) for a in esr_lite.load_likelihood(n)) for n in names]
    return _LIKS


def pool_map(fn, jobs):
    ctx = mp.get_context('spawn')
    with ctx.Pool(WORKERS, initializer=reopt_top._init_worker) as p:
        for res in p.imap_unordered(fn, jobs):
            yield res


# ------------------------------------------------------------------ optimisation passes
def run_pass(rows, path, n_random, seed0):
    done = {r['fn'] for r in read_jsonl(path)}
    todo = [r for r in rows if r['fn'] not in done]
    if not todo:
        return
    L = liks()
    jobs = [(r, L, n_random, reopt_top.fn_seed(r['fn'], seed0)) for r in todo]
    for n, res in enumerate(pool_map(reopt_top.work, jobs), 1):
        append_jsonl(path, res)
        if n % 10 == 0 or n == len(jobs):
            log(f'    {os.path.basename(path)}: {n}/{len(jobs)}')


def converge(tag, rows, pass1_path=None, base_random=30, step=10, tol=TOL,
             min_passes=MIN_PASSES, max_passes=MAX_PASSES):
    """Returns {fn: state}; state has per-cluster best params/nll and the pass history."""
    import numpy as np
    state_path = f'{OUT}/{tag}_converged.jsonl'
    states = {s['fn']: s for s in read_jsonl(state_path)}
    rows = [r for r in rows if r['fn'] not in states]
    if not rows:
        return states
    meta = {r['fn']: r for r in rows}
    cur = {}    # fn -> dict(params, nll_fine per cluster, history)
    active = list(rows)
    for it in range(1, max_passes + 1):
        path = pass1_path if (it == 1 and pass1_path) else f'{OUT}/{tag}_pass{it}.jsonl'
        if it > 1:
            for r in active:
                r['p_stored'] = cur[r['fn']]['params']
        log(f'  [{tag}] pass {it}: {len(active)} functions, {base_random + step * (it - 1)} random starts')
        run_pass(active, path, base_random + step * (it - 1), seed0=1000 * it)
        res = {o['fn']: o for o in read_jsonl(path)}
        nxt = []
        for r in active:
            o = res.get(r['fn'])
            if o is None:
                continue
            # entries written before reopt_top saved per-cluster nll@N_FINE only have the
            # (validity-checked, near-identical) nll@N_VERIFY per cluster
            new_nll = [v if v == v else math.inf
                       for v in o.get('per_cluster_nll_fine', o['per_cluster_nll'])]
            if r['fn'] not in cur:
                cur[r['fn']] = {'params': [list(p) for p in o['params']], 'nll': new_nll, 'history': [],
                                'nll_stored_fine': o['nll_stored_fine'],
                                'k': o.get('k') or reopt_top.get_eq(r['fn'])[1]}
            c = cur[r['fn']]
            prev_tot = sum(c['nll'])
            for j in range(len(new_nll)):
                if new_nll[j] < c['nll'][j]:
                    c['nll'][j], c['params'][j] = new_nll[j], o['params'][j]
            tot = sum(c['nll'])
            c['history'].append(sum(new_nll))
            improved = (prev_tot - tot) if it > 1 else math.inf
            if it < min_passes or (np.isfinite(improved) and improved > tol) or \
                    (it > 1 and not np.isfinite(prev_tot) and np.isfinite(tot)):
                nxt.append(r)
        active = nxt
        if not active:
            break
    for fn, c in cur.items():
        m = meta[fn]
        s = {k_: m[k_] for k_ in ('comp', 'idx', 'fn', 'DL', 'nll', 'codelen', 'ayfeyn') if k_ in m}
        s.update({'params': c['params'], 'nll_fine_clusters': c['nll'], 'history': c['history'],
                  'nll_stored_fine': c['nll_stored_fine'], 'k': c['k'],
                  'converged': fn not in {r['fn'] for r in active},
                  'is_profile': m.get('is_profile', False), 'profile': m.get('profile')})
        append_jsonl(state_path, s)
        states[fn] = s
    return states


# ------------------------------------------------------------------ codelen + quad
def codelen_work(args):
    s, L = args
    import numpy as np
    import codelen_lite
    eq, k = reopt_top.get_eq(s['fn'])
    per = []
    for c, lik in enumerate(L):
        if not np.isfinite(s['nll_fine_clusters'][c]):
            per.append({'total': math.inf, 'nll': math.inf, 'codelen': math.inf,
                        'params': s['params'][c][:k], 'pinned': []})
            continue
        per.append(codelen_lite.best_description(eq, k, lik, s['params'][c][:k],
                                                 reopt_top.N_FINE, reopt_top.N_VERIFY))
    out = dict(s)
    out['params'] = [[float(v) for v in b['params']] for b in per]
    out['nll_final_clusters'] = [b['nll'] for b in per]
    out['codelen_clusters'] = [b['codelen'] for b in per]
    out['pinned'] = [b['pinned'] for b in per]
    out['nll_final'] = float(sum(b['nll'] for b in per))
    out['codelen_final'] = float(sum(b['codelen'] for b in per))
    out['DL_final'] = out['nll_final'] + out['codelen_final'] + s['ayfeyn']
    return out


def finalise(tag, states):
    cl_path = f'{OUT}/{tag}_codelen.jsonl'
    done = {o['fn'] for o in read_jsonl(cl_path)}
    todo = [s for fn, s in states.items() if fn not in done]
    if todo:
        log(f'  [{tag}] codelen for {len(todo)} functions')
        L = liks()
        for n, o in enumerate(pool_map(codelen_work, [(s, L) for s in todo]), 1):
            append_jsonl(cl_path, o)
            if n % 20 == 0 or n == len(todo):
                log(f'    codelen {n}/{len(todo)}')
    q_path = f'{OUT}/{tag}_quad.jsonl'
    n_in, n_q = len(read_jsonl(cl_path)), len(read_jsonl(q_path))
    if n_q < n_in:
        log(f'  [{tag}] adaptive-quadrature check ({n_in - n_q} functions)')
        subprocess.run([PY_QUAD, f'{CLASH}/overnight_quad.py', cl_path, q_path, str(WORKERS)],
                       stdout=open(f'{OUT}/quad_stdout.log', 'a'), stderr=subprocess.STDOUT, check=False)


def all_final(profiles=False):
    """fn -> final record (codelen + quad) across every stage. ESR functions and
    standard profiles are kept apart: a profile can share its string with an ESR
    function (Isothermal = a0/x**2, comp 5) and must not overwrite it, or vice versa."""
    import glob
    recs = {}
    for qp in sorted(glob.glob(f'{OUT}/*_quad.jsonl')):
        for o in read_jsonl(qp):
            if 'DL_rank' not in o:   # e.g. lik_front_quad.jsonl (likelihood-only records)
                continue
            if bool(o.get('is_profile')) != profiles:
                continue
            # NaN DL (codelen of an infinite parameter) -> inf: a NaN key mis-orders Python's sort
            for key in ('DL_rank', 'DL_final', 'DL_quad'):
                if key in o and not (o[key] == o[key]):
                    o[key] = math.inf
            # keep the record at the best fit (lowest unpinned -logL): the DL is defined at the
            # maximum-likelihood point (+ snapping); records of the same fit -> lower DL_rank
            prev = recs.get(o['fn'])
            if prev is None:
                recs[o['fn']] = o
                continue
            fo, fp = _fit_nll(o), _fit_nll(prev)
            if fo < fp - 1e-6 or (abs(fo - fp) <= 1e-6 and o['DL_rank'] < prev['DL_rank']):
                recs[o['fn']] = o
    return recs


def _fit_nll(o):
    v = sum(o.get('nll_fine_clusters', [math.inf]))
    return v if v == v else math.inf


# ------------------------------------------------------------------ tables
def build_tables():
    import numpy as np
    os.makedirs(TABLES, exist_ok=True)
    funcs = all_final()
    profs = list(all_final(profiles=True).values())

    full = reopt_top.build_pool(COMPS, top=None)
    rank_rep = {r['fn']: i for i, r in enumerate(full)}

    ranked = sorted(funcs.values(), key=lambda r: r['DL_rank'])
    groups, first_of = {}, {}
    for i, r in enumerate(ranked):
        key = tuple(np.round(r['nll_final_clusters'], 2)) + (round(r['codelen_final'], 1),)
        if key in first_of:
            groups[r['fn']] = first_of[key]
        else:
            first_of[key] = i
    rank_new = {r['fn']: i for i, r in enumerate(ranked)}

    def fmt(v, nd=2):
        return '' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) and math.isfinite(v) else str(v))

    cols = ['rank', 'comp', 'function', 'DL_final', 'DL_rank', 'status', 'nll_final', 'codelen_final',
            'ayfeyn', 'nll_quad', 'DL_reported', 'rank_reported', 'nll_reported', 'n_params_pinned_0',
            'same_fit_as_rank']
    with open(f'{TABLES}/best50.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(ranked[:50]):
            w.writerow([i, r['comp'], r['fn'], fmt(r['DL_final']), fmt(r['DL_rank']), r['status'],
                        fmt(r['nll_final']), fmt(r['codelen_final']), fmt(r['ayfeyn']), fmt(r['nll_quad']),
                        fmt(r['DL']), rank_rep.get(r['fn'], ''), fmt(r['nll']),
                        sum(len(p) for p in r['pinned']), groups.get(r['fn'], '')])

    with open(f'{TABLES}/convergence.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank_final', 'rank_reported', 'comp', 'function', 'status', 'converged', 'n_passes',
                    'nll_reported', 'nll_stored@5000', 'nll_pass_history@5000', 'nll_best_opt@5000',
                    'nll_final@5000', 'nll_quad', 'codelen_reported', 'codelen_final', 'DL_reported',
                    'DL_final', 'DL_rank', 'n_params_pinned_0', 'same_fit_as_rank'])
        for i, r in enumerate(ranked):
            w.writerow([i, rank_rep.get(r['fn'], ''), r['comp'], r['fn'], r['status'], r['converged'],
                        len(r['history']), fmt(r['nll']), fmt(r['nll_stored_fine']),
                        ' | '.join(fmt(h) for h in r['history']), fmt(float(sum(r['nll_fine_clusters']))),
                        fmt(r['nll_final']), fmt(r['nll_quad']), fmt(r['codelen']), fmt(r['codelen_final']),
                        fmt(r['DL']), fmt(r['DL_final']), fmt(r['DL_rank']),
                        sum(len(p) for p in r['pinned']), groups.get(r['fn'], '')])

    rows = []
    for r in full:
        rec = funcs.get(r['fn'])
        best = rec['DL_rank'] if rec else r['DL']
        rows.append((best, r, rec))
    rows.sort(key=lambda t: t[0])
    with open(f'{TABLES}/all_functions.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'comp', 'function', 'DL_best', 'source', 'status', 'DL_final', 'DL_reported',
                    'rank_reported', 'nll_reported', 'nll_final'])
        for i, (best, r, rec) in enumerate(rows):
            w.writerow([i, r['comp'], r['fn'], fmt(best), 'reoptimised' if rec else 'reported (not reoptimised)',
                        rec['status'] if rec else '', fmt(rec['DL_final']) if rec else '', fmt(r['DL']),
                        rank_rep[r['fn']], fmt(r['nll']), fmt(rec['nll_final']) if rec else ''])

    with open(f'{TABLES}/profiles.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['profile', 'complexity', 'function', 'DL_final', 'DL_rank', 'status', 'nll_final',
                    'codelen_final', 'aifeyn', 'nll_quad', 'converged', 'nll_pass_history@5000',
                    'DL_previous_file', 'nll_previous_file'])
        for r in sorted(profs, key=lambda r: r['DL_rank']):
            w.writerow([r['profile'], r['comp'], r['fn'], fmt(r['DL_final']), fmt(r['DL_rank']), r['status'],
                        fmt(r['nll_final']), fmt(r['codelen_final']), fmt(r['ayfeyn']), fmt(r['nll_quad']),
                        r['converged'], ' | '.join(fmt(h) for h in r['history']), fmt(r['DL']), fmt(r['nll'])])

    # Pareto: a function string can occur at several complexities (different trees that
    # simplify to the same expression). Score every re-optimised function at EACH
    # complexity where it occurs, with that complexity's own ayfeyn (fit and codelen are
    # the same), rather than only at the complexity build_pool's dedupe happened to keep.
    with open(f'{TABLES}/pareto.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['complexity', 'best_function', 'DL_at_this_comp', 'status', 'nll_final', 'codelen_final',
                    'ayfeyn_this_comp', 'front_DL (min over comps <= this)', 'n_reoptimised_in_comp',
                    'best_reported_function', 'best_reported_DL'])
        front = math.inf
        for comp in COMPS:
            comp_rows = reopt_top.build_pool([comp], top=None)
            mine = []
            for row in comp_rows:
                rec = funcs.get(row['fn'])
                if rec is not None:
                    dl = rec['DL_rank'] - rec['ayfeyn'] + row['ayfeyn'] if math.isfinite(rec['DL_rank']) else math.inf
                    mine.append((dl, row, rec))
            mine.sort(key=lambda t: t[0])
            b = mine[0] if mine else None
            if b and math.isfinite(b[0]):
                front = min(front, b[0])
            w.writerow([comp, b[2]['fn'] if b else '', fmt(b[0]) if b else '', b[2]['status'] if b else '',
                        fmt(b[2]['nll_final']) if b else '', fmt(b[2]['codelen_final']) if b else '',
                        fmt(b[1]['ayfeyn']) if b else '', fmt(front), len(mine),
                        comp_rows[0]['fn'] if comp_rows else '', fmt(comp_rows[0]['DL']) if comp_rows else ''])
    if not TEST:
        import shutil
        shutil.copytree(TABLES, MIRROR, dirs_exist_ok=True)
    return ranked, rank_new


def write_readme(notes):
    with open(f'{TABLES}/README.md', 'w') as f:
        f.write('# Overnight re-optimisation of CLASH sqrt-grid ESR results\n\n')
        f.write(f'Last updated {time.strftime("%Y-%m-%d %H:%M")}. Method: see the docstring of '
                '`overnight.py` (and `reopt_top.py`, `codelen_lite.py`, `overnight_quad.py`).\n\n')
        f.write('## Files\n\n'
                '- `best50.csv` -- best 50 functions over all complexities, by DL_rank\n'
                '- `convergence.csv` -- every re-optimised function: pass history, convergence, quad check\n'
                '- `all_functions.csv` -- every function in comps 1-10 with its rank; re-optimised ones use '
                'DL_rank, the rest their reported DL (marked as such)\n'
                '- `profiles.csv` -- standard profiles refit on the same data/integrator\n'
                '- `pareto.csv` -- best function per complexity (for the Pareto plot)\n\n')
        f.write('## Column meanings\n\n'
                '- DL_final = sum over clusters of (nll at N=5000 + recomputed codelen) + ayfeyn\n'
                '- DL_rank = DL_final if the adaptive-quadrature nll agrees (status OK); the quad-based DL '
                'if not (GRID-ART, upper bound); inf if INVALID\n'
                '- same_fit_as_rank: identical per-cluster fit and codelen to a better-ranked row '
                '(algebraically equivalent rewrite)\n'
                '- codelen is recomputed with the Fisher matrix at the final point. match.py keeps the '
                'pre-snap Delta for surviving params after snapping, which under-counts codelen; so '
                'stored DLs of functions that were NOT re-optimised can be a few nats optimistic\n\n')
        f.write('## Run log\n\n')
        for n in notes:
            f.write(f'- {n}\n')
    if not TEST:
        import shutil
        os.makedirs(MIRROR, exist_ok=True)
        shutil.copy(f'{TABLES}/README.md', f'{MIRROR}/README.md')


# ------------------------------------------------------------------ main
def profile_rows():
    rows = []
    for line in open(PROFILES_FILE):
        if line.startswith('#') or not line.strip():
            continue
        parts = line.split()
        fn = line.split('"')[1]
        rows.append({'comp': int(parts[1]), 'idx': -1, 'fn': fn, 'DL': float(parts[4]),
                     'nll': float(parts[3]), 'codelen': float(parts[5]), 'ayfeyn': float(parts[6]),
                     'is_profile': True, 'profile': parts[0]})
    return rows


def with_stored(rows):
    need = [r for r in rows if 'p_stored' not in r]
    if need:
        reopt_top.attach_stored_params(need, len(liks()))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    notes = []
    log('overnight start')
    while not TEST and os.popen('pgrep -f "reopt_top.py --top 100"').read().split():
        time.sleep(30)
    full = reopt_top.build_pool(COMPS, top=None)
    by_fn = {r['fn']: r for r in full}

    def stage(tag, rows, profiles=False, **kw):
        t0 = time.time()
        log(f'STAGE {tag}: {len(rows)} functions')
        states = converge(tag, rows if profiles else with_stored(rows), **kw)
        finalise(tag, states)
        ranked, _ = build_tables()
        n_conv = sum(states[r['fn']]['converged'] for r in rows if r['fn'] in states)
        notes.append(f'{tag}: {len(rows)} functions, {n_conv} converged within {MAX_PASSES} passes, '
                     f'{(time.time() - t0) / 3600:.1f} h')
        write_readme(notes)
        log(f'STAGE {tag} done ({(time.time() - t0) / 60:.0f} min)')
        return ranked

    # B1: global top 100; reuse the already-finished first pass
    b1 = [dict(r) for r in full[:B1_N]]
    stage('B1', b1, pass1_path=B1_PASS1, **STAGE_KW)

    # standard profiles: much bigger budget, tighter tolerance
    prof = profile_rows()[:2] if TEST else profile_rows()
    for r in prof:
        _, k = reopt_top.get_eq(r['fn'])
        r['p_stored'] = [[0.0] * k for _ in range(len(liks()))]
    stage('PROFILES', prof, profiles=True, **PROFILE_KW)

    # per complexity, for the Pareto front
    done = set(all_final())
    for comp in COMPS_PERCOMP:
        comp_pool = [r for r in full if r['comp'] == comp]
        n = PERCOMP_N
        for ext in range(PERCOMP_MAX_EXT + 1):
            rows = [dict(r) for r in comp_pool[:n] if r['fn'] not in done]
            if rows:
                stage(f'C{comp}_{ext}', rows, **STAGE_KW)
                done |= {r['fn'] for r in rows}
            recs = all_final()
            mine = sorted([recs[r['fn']] for r in comp_pool[:n] if r['fn'] in recs], key=lambda r: r['DL_rank'])
            rep_rank = {r['fn']: i for i, r in enumerate(comp_pool)}
            late = [r for r in mine[:3] if rep_rank[r['fn']] >= max(5, n - PERCOMP_N)]
            if not late or n >= len(comp_pool):
                break
            notes.append(f'comp {comp}: {late[0]["fn"]} (reported rank {rep_rank[late[0]["fn"]]} in comp) '
                         f'entered the comp top 3 -> extending to {n + PERCOMP_N}')
            n += PERCOMP_N

    # further global batches while they keep feeding the top 50
    for b in range(2, MAX_BATCHES + 1):
        rows = [dict(r) for r in full[100 * (b - 1):100 * b] if r['fn'] not in set(all_final())]
        if not rows:
            continue
        if os.path.exists(f'{OUT}/STOP_BATCHES'):
            notes.append(f'global batches stopped before B{b}: ' + open(f'{OUT}/STOP_BATCHES').read().strip())
            write_readme(notes)
            break
        ranked = stage(f'B{b}', rows, **STAGE_KW)
        top50 = {r['fn'] for r in ranked[:50]}
        entered = [r['fn'] for r in rows if r['fn'] in top50]
        notes.append(f'B{b}: {len(entered)} functions entered the top 50' +
                     (f' (e.g. {entered[0]})' if entered else ' -> stopping'))
        write_readme(notes)
        if not entered:
            break
    build_tables()
    write_readme(notes + ['ALL STAGES FINISHED'])
    log('overnight finished')


if __name__ == '__main__':
    main()
