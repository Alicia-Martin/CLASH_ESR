"""Run ESR (test_all -> test_all_Fisher -> match) on one CLASH cluster with a restricted
function library. Same calls as fit_galaxy() in esr_WL_CLASH.py; only fn_set and run_name
are arguments, so production outputs are not touched.

Run from the ESR root (the folder that contains esr/ and esr/data_fixed_cosmo/):
    mpirun -np 8 python run_verify_clash.py rxj2248 --fn-set clash_top300 --run-name verify_top300
"""
import argparse
import time

from mpi4py import MPI

# newer SciPy removed scipy.integrate.cumtrapz (renamed cumulative_trapezoid, same function);
# match.py's integral fallback still calls the old name
import scipy.integrate
if not hasattr(scipy.integrate, 'cumtrapz'):
    scipy.integrate.cumtrapz = scipy.integrate.cumulative_trapezoid

import esr.fitting.test_all
import esr.fitting.test_all_Fisher
import esr.fitting.match
from esr.fitting.WL_likelihood_CLASH import WLLikelihood

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

ap = argparse.ArgumentParser()
ap.add_argument('cluster')
ap.add_argument('--fn-set', required=True)       # clash_top300 or clash_screen_200_1000
ap.add_argument('--run-name', required=True)     # verify_top300 or verify_screen
ap.add_argument('--comps', default='5,7,8,9,10')
ap.add_argument('--method', default='Nelder-Mead')
ap.add_argument('--no-log-opt', action='store_true')
ap.add_argument('--data-dir', default='data/CLASH_fixed_cosmo')
ap.add_argument('--num-points', type=int, default=5000)
ap.add_argument('--resume', action='store_true',
                help='skip stages whose final output file already exists (after a crash)')
ap.add_argument('--nconv-max', type=int, default=None,
                help='cap on Nconv (starts that must agree within 0.5) in every test_all stage; '
                     'default: test_all\'s own values (100-500)')
ap.add_argument('--niter-max', type=int, default=None, help='cap on Niter (starts per stage)')
a = ap.parse_args()

if a.nconv_max or a.niter_max:
    # test_all.main hard-codes Niter/Nconv per stage and calls the module-level optimise_fun:
    # clamp them there instead of editing test_all.py (production settings untouched)
    _optimise_fun = esr.fitting.test_all.optimise_fun

    def _capped(*args, **kw):
        if a.niter_max and 'Niter' in kw:
            kw['Niter'] = min(kw['Niter'], a.niter_max)
        if a.nconv_max and 'Nconv' in kw:
            kw['Nconv'] = min(kw['Nconv'], a.nconv_max)
        if 'Niter' in kw and 'Nconv' in kw:
            kw['Nconv'] = min(kw['Nconv'], kw['Niter'])
        return _optimise_fun(*args, **kw)
    esr.fitting.test_all.optimise_fun = _capped

log_opt = not a.no_log_opt
name = a.cluster
data_file = f'{a.data_dir}/{name}_ESD.txt'
cov_file = f'{a.data_dir}/{name}_cov_matrix.npy'
run_name = f'{a.run_name}_{name}' + ('_log' if log_opt else '')

# sqrt-grid integrator (esd_fixed.py), as the CLASH tables; needs the WL_likelihood_CLASH.py
# that takes integrator= / num_points=
likelihood = WLLikelihood(data_file, cov_file, run_name, data_dir=None, fn_set=a.fn_set, physicalize=False,
                          integrator='sqrt', num_points=a.num_points)
import esr.fitting.WL_likelihood_CLASH as _wl
if getattr(likelihood, 'integrator', None) != 'sqrt' or not hasattr(likelihood, '_esd_fixed'):
    raise SystemExit(f'sqrt integrator not active: {_wl.__file__} is not the likelihood with integrator=')
if rank == 0:
    import sys as _sys
    print('likelihood file:', _wl.__file__, flush=True)
    print('integrator:', _sys.modules[likelihood._esd_fixed.__module__].__file__,
          ' num_points:', a.num_points, flush=True)
    print('MPI size:', comm.Get_size(), flush=True)
    print('Nconv cap:', a.nconv_max, ' Niter cap:', a.niter_max, flush=True)
    # several jobs (one per comp) share these dirs: create them here, race-free
    import os
    for d in (likelihood.base_out_dir, likelihood.out_dir, likelihood.temp_dir):
        os.makedirs(d, exist_ok=True)
comm.Barrier()

import os


def _done(fname):
    return a.resume and os.path.exists(os.path.join(likelihood.out_dir, fname))


for comp in [int(c) for c in a.comps.split(',')]:
    if _done(f'codelen_matches_comp{comp}.dat'):
        if rank == 0:
            print(f'cluster {name} comp {comp}: already done, skipped', flush=True)
        continue
    if rank == 0:
        print(f'cluster {name}  comp {comp}  fn_set {a.fn_set}  run {run_name}  '
              f'method {a.method}  log_opt {log_opt}', flush=True)
    start = time.time()
    if not _done(f'negloglike_comp{comp}.dat'):
        esr.fitting.test_all.main(comp, likelihood, try_integration=False, log_opt=log_opt, method=a.method,
                                  ignore_previous_eqns=True)
    elif rank == 0:
        print(f'  fits: reusing negloglike_comp{comp}.dat', flush=True)
    comm.Barrier()
    if not _done(f'derivs_comp{comp}.dat'):
        esr.fitting.test_all_Fisher.main(comp, likelihood, tmax=5, try_integration=False)
    elif rank == 0:
        print(f'  Fisher: reusing derivs_comp{comp}.dat', flush=True)
    comm.Barrier()
    # rank 0 writes derivs_comp*.dat; other nodes may not see it yet (shared filesystem lag)
    derivs = os.path.join(likelihood.out_dir, f'derivs_comp{comp}.dat')
    for _ in range(120):
        os.listdir(likelihood.out_dir)
        if os.path.exists(derivs):
            break
        time.sleep(5)
    else:
        print(f'rank {rank}: {derivs} still not visible after 10 min', flush=True)
    comm.Barrier()
    esr.fitting.match.main(comp, likelihood, tmax=5, try_integration=False)
    comm.Barrier()
    if rank == 0:
        print(f'cluster {name} comp {comp} done in {time.time() - start:.0f} s', flush=True)
