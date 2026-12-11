import numpy as np
import sys
from mpi4py import MPI
from sympy import *
import sympy
import time
import matplotlib.pyplot as plt

import esr.fitting.test_all
import esr.fitting.test_all_Fisher
import esr.fitting.match
# import esr.fitting.combine_DL
import esr.fitting.plot
from esr.fitting.likelihood import Likelihood
from esr.generation.simplifier import time_limit
from esr.fitting.sympy_symbols import *
import esr.plotting.plot
import esr.generation.simplifier as simplifier
from esr.fitting.fit_single import fit_from_string
from esr.fitting.WL_likelihood_CLASH import WLLikelihood
# from esr.fitting.WL_likelihood_2 import WLLikelihood
import esr.fitting.plot_Hull
import esr.fitting.compare_methods
from esr.esd import ExcessSurfaceDensity
from esr.esd_2 import ExcessSurfaceDensity as ExcessSurfaceDensity2
import esr.fitting.combine_comp
import esr.fitting.combine_galaxies
import jax.numpy as jnp
import jax
jax.config.update("jax_enable_x64", True)
jax.numpy.array(1, dtype=int)


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def plot_single(fcn, measured, likelihood, ax1, ax2, max_param=4, tmax=5, try_integration=False, xscale='linear', yscale='linear'):
        fcn_i = fcn.replace('\'', '')

        

        # fig  = plt.figure(figsize=(7,5))
        # ax1  = fig.add_axes([0.10,0.10,0.70,0.85])

        
        k = simplifier.count_params([fcn_i], max_param)[0]


        fcn_i, eq= likelihood.run_sympify(fcn_i, tmax=tmax, try_integration=try_integration)
        print('eq:', eq)
        


        if k == 0:
            if likelihood.physicalize:
                rho0, rs = sympy.symbols("rho0 rs", real=True)
                eq_numpy = sympy.lambdify([x, rho0, rs], eq, modules=["jax"])
            else:
                eq_numpy = sympy.lambdify([x], eq, modules=["jax"])
        elif k > 1:
            all_a = ' '.join([f'a{i}' for i in range(k)])
            all_a = list(sympy.symbols(all_a, real=True))
            if likelihood.physicalize:
                all_a += sympy.symbols("rho0 rs", real=True)
                # rho0, rs = sympy.symbols("rho0 rs", real=True)
                # eq_numpy = sympy.lambdify([x, a0, rho0, rs], eq, modules=["jax"])
            eq_numpy = sympy.lambdify([x] + all_a, eq, modules=["jax"])
        else:
            if likelihood.physicalize:
                rho0, rs = sympy.symbols("rho0 rs", real=True)
                eq_numpy = sympy.lambdify([x, a0, rho0, rs], eq, modules=["jax"])
            else:
                eq_numpy = sympy.lambdify([x, a0], eq, modules=["jax"])

        # G = 4.302e-6  # kpc km^2 / (Msun s^2)

        # def r1_from_a0(a0):
        #     return 0.0731 * (a0)**(3/2)

        # def rs_from_r1(r1):
        #     return r1 / 2.16258


        # def rho_sis(r, a0):
        #     return a0**2 / (2 * jnp.pi * G * r**2)

        # def rho_nfw(r, rs, rho_s):
        #     x = r / rs
        #     return rho_s / (x * (1 + x)**2)


        #     rho = jnp.where(r <= r1,
        #                     rho_sis(r, a0),
        #                     rho_nfw(r, rs, rho_s))
        #     return rho * 1000**3 /1e12
            
        ypred = eq_numpy(likelihood.xvar, *measured)
        print('measured', measured)
        print('ypred', ypred)

        # print('ypred', eq_numpy(0, *measured))

    
        # esd = ExcessSurfaceDensity.calculate(likelihood.xvar, eq_numpy, params=measured)
        # x_array = np.linspace(0.1, np.max(likelihood.xvar), 1000)
        x_array = np.linspace(np.min(likelihood.xvar), np.max(likelihood.xvar), 1000)

        # print('first esd')
        esd = ExcessSurfaceDensity.calculate(x_array, eq_numpy, params=measured, num_points=120)
        esd = esd.squeeze()  # Ensure esd is a 1D array
        # print('min_x_array:', np.min(likelihood.xvar), 'max_x_array:', np.max(likelihood.xvar))
        # print(esd)
        # print('done')


        # print('esd_radii')
        esd_radii = ExcessSurfaceDensity.calculate(likelihood.xvar, eq_numpy, params=measured)
        # print('esd_radii', esd_radii)

        loss_template = likelihood.get_loss(eq_numpy, value='evaluate')
        chi2_fcn = likelihood.get_wrapped_like(loss_template)
        negloglike_value = chi2_fcn(measured, likelihood.xvar, likelihood.yvar, likelihood.yerr)
        # dif_in_esd = np.abs(esd_radii - esd_radii_2)
        # # print('esd_radii', esd_radii)
        # print('esd_radii_2', esd_radii_2)
        # print('dif_in_esd', dif_in_esd/esd_value)
        print('negloglike', negloglike_value)
        # sys.exit()
        y_pred2 = eq_numpy(x_array, *measured)
        ax1.plot(x_array, esd, label=fcn_i)
        #plot esd radii
        ax1.errorbar(likelihood.xvar, likelihood.yvar, yerr=likelihood.yerr, fmt='.')
        ax1.set_xscale(xscale)
        ax1.set_yscale(yscale)
        #legned
        ax1.legend()
        #limit at 10-6 y axis
        # ax1.set_ylim(bottom=1e-6)

        # plt.show()

        #Plot density
        # fig2 = plt.figure(figsize=(7,5))
        # ax2  = fig2.add_axes([0.10,0.10,0.70,0.85])

        if np.isscalar(y_pred2):
            ax2.plot(x_array, [y_pred2]*len(x_array))
        else:
            ax2.plot(x_array, y_pred2)
        ax2.set_xscale(xscale)
        ax2.set_yscale(yscale)
        # ax2.set_ylim(bottom=1e-6)
        # plt.show()

def run_fit_single(data_file, cov_file, run_name, fn, log_opt, method, ax1, ax2):
        basis_functions = [["x", "a"],  # type0
                ["inv", "abs", "log", "exp", "re", "im"],  # type1
                ["+", "*", "-", "/", "pow"]]  # type2
        
        # print(run_name)

        #Likelihood
        likelihood = WLLikelihood(data_file, cov_file, run_name, data_dir=None, fn_set = 'core_maths', physicalize=False) 

        # print('fn:', fn)
        print('xvar:', likelihood.xvar)
        # print(likelihood.xvar, likelihood.yvar, likelihood.yerr) 
        # sys.exit()

        chi2, DL, labels, params, delta,  codelen, aifeyn = fit_from_string(fn,
                                                        basis_functions,
                                                        likelihood,
                                                        pmin = -50,
                                                        pmax = 50,
                                                        method = method,
                                                        try_integration = False,
                                                        verbose=True,
                                                        log_opt=log_opt,
                                                        return_params=True)
        
        plot_single(fn, params, likelihood, ax1, ax2, xscale='log', yscale='linear')


        # M200, r200, error_M200 = likelihood.M_delta(200, eq_numpy, params, delta)

        return chi2, params, DL


def fit_galaxy(data_file, cov_file, run_name, comp, try_integration=False, method="Nelder-Mead", log_opt=True):
    if log_opt:
        log = '_log'
    else:
        log = ''

    #Likelihood
    likelihood = WLLikelihood(data_file, cov_file, run_name + log, data_dir=None, fn_set = 'core_maths', physicalize=False)  
    
    # run esr
    esr.fitting.test_all.main(comp, likelihood, try_integration=try_integration, log_opt=log_opt, method=method, ignore_previous_eqns=True)
    esr.fitting.test_all_Fisher.main(comp, likelihood, tmax=5, try_integration=try_integration)
    esr.fitting.match.main(comp, likelihood, tmax=5, try_integration=try_integration)
    # esr.fitting.combine_DL.main(comp, likelihood)
    # esr.fitting.plot.main(comp, likelihood, tmax=5, try_integration=try_integration, xscale='log', yscale='log')

     
    
###########################################################################
                                 # MAIN #
###########################################################################

method = 'Nelder-Mead'
log_opt = True
# name = 'macsj1149'
name = 'rxj2248'
# data_file = 'esr/data_CLASH/' + str(name) + '_ESD.txt'
# cov_file = 'esr/data_CLASH/' + str(name) + '_cov_matrix.npy'
# run_name = 'WL_CLASH' + str(name)

data_file = 'data/CLASH_fixed_cosmo/' + str(name) + '_ESD.txt'
cov_file = 'data/CLASH_fixed_cosmo/' + str(name) + '_cov_matrix.npy'
run_name = 'WL_CLASH_fixed' + str(name)

# fn =  '1/(a0 + 2*x)'

# fn = 'pow(Abs(a0 - x),(pow(Abs(a1),(-x))))'

# fn = 'a1/x**2 + x/a0'

# fn =  '1/(x*(-a0 + x) - x)'

# fn = '1/(x*(x - a0))'

# fn = '1/x**2'


fn =  '(a0/pow(Abs(a1),x) + a2)/x'

fn = 'pow(Abs(a0 - x),(pow(Abs(a1),x)))'
fn = 'a0/(a1 - x**3)'

# fn = 'a0/(x*(a1 + x)*(a1 + x**2))' #Burkert
# fn = 'a0*exp(a1 * x**a2)' #einsato

# fn = '-a1 + 1/(x*(-a0 + x) - x)'
# fn = 'a0/(a1 - x**3)'
# fn = ' 1/(x*(-a0 + x) - x)'
# fn = '1/(x*(-a0 + x) - x) '

if rank == 0:
    print('method:', method, ', log_opt:', log_opt, 'fn:', fn, flush=True)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)



start = time.time()
chi2, params, algo = run_fit_single(data_file, cov_file,  run_name, fn, log_opt, method, ax1, ax2)
print(chi2, params)
end = time.time()
print('Total time taken:', end - start, flush=True)
plt.legend()
plt.show()

if rank == 0:
    print('Total time taken:', end - start, flush=True)

# ----------------------------------------------------------------------------


# if rank == 0:
#     print('method:', method, ', log_opt:', log_opt, "cluster:", name, flush=True)

# start = time.time()
# fit_galaxy(data_file, cov_file, run_name, comp, try_integration=try_integration, method=method, log_opt=log_opt)
# end = time.time()

# if rank == 0:
#     print('Total time taken:', end - start, flush=True)
    