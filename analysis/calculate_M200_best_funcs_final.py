# M200 posteriors of the best CLASH ESR functions, from the final results.
#   * inputs: results_final/masses/inputs (from make_mass_inputs_final.py): deduplicated final table,
#     converged per-cluster params and Delta;
#   * likelihood: WL_likelihood_CLASH with the sqrt-grid integrator at N=5000 (as the final DLs);
#   * outputs in results_final/masses/esr/;
#   * --clusters a,b,c to split the clusters over processes without mpirun; --no-mcmc-rerun.
import numpy as np
import sys
import os as _os
import types as _types
_HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, _HERE)
try:
    import quadax  # noqa: F401
except ImportError:   # esr/esd.py imports quadax.quadgk at the top; not used here
    sys.modules['quadax'] = _types.SimpleNamespace(quadgk=None)
from sympy import *
import sympy

from esr.fitting.likelihood import Likelihood
from esr.generation.simplifier import time_limit
from esr.fitting.sympy_symbols import *
import esr.generation.simplifier as simplifier
from esr.fitting.fit_single import fit_from_string
from esr.fitting.WL_likelihood_CLASH import WLLikelihood
from esr.esd import ExcessSurfaceDensity
from numpyro import deterministic
from esr.fitting.fit_single import fit_from_string
from numpyro.diagnostics import gelman_rubin

import jax
jax.config.update("jax_enable_x64", True)
jax.numpy.array(1, dtype=int)

import jax.numpy as jnp

import corner
import numpyro.distributions as dist
from numpyro.infer.util import init_to_value, init_to_uniform
from numpyro.infer.initialization import init_to_median

import numpyro
from numpyro.infer import MCMC, NUTS
import jax.numpy as jnp
import jax.random
from matplotlib.colors import LogNorm
from scipy.stats import multivariate_normal
from astropy.cosmology import FlatLambdaCDM
import os
import csv
from mpi4py import MPI

from numpyro import sample, factor, deterministic
from numpyro.distributions import Uniform
from matplotlib import pyplot as plt

import pickle


#calculate mass for best fit params
import jax.numpy as jnp
from jax import jit, grad
from scipy.interpolate import interp1d
from scipy.optimize import root_scalar
import numpy as np
from scipy.optimize import fsolve


#-----------------------------------------M200----------------------------------
def _rho_crit_Msun_Mpc3(z):
    """Critical density at redshift z in M_sun / Mpc^3 (flat LCDM, H0=70, Om=0.3).
    Same physics as the rho_crit() nested inside get_M_delta_2, factored out so the
    robustness diagnostic uses an identical value."""
    G = 6.67430e-11
    H0 = 70.0 * 1e3 / (3.086e22)
    H_z = H0 * np.sqrt(0.27 * (1 + z) ** 3 + 0.73)   # Umetsu 2014: Om=0.27, OL=0.73
    rho_crit_si = (3 * H_z ** 2) / (8 * np.pi * G)
    M_sun = 1.98847e30
    Mpc = 3.085677581e22
    return rho_crit_si * (Mpc ** 3) / M_sun


def _enclosed_mass_grid(fcn_i, params, r_vals):
    """Cumulative M(<r) = int 4 pi rho r^2 dr on r_vals (trapezoid), matching the
    integrator used in get_M_delta_2. rho = fcn_i(r, *params) * 1e12 [M_sun/Mpc^3]."""
    r_vals = jnp.asarray(r_vals)
    rho = fcn_i(r_vals, *params) * 1e12
    integrand = 4 * jnp.pi * rho * r_vals ** 2
    M = jnp.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(r_vals))
    M = jnp.concatenate([jnp.array([0.0]), M])
    return np.asarray(M)


def _m200_on_grid(fcn_i, params, delta, rho_c, r_min=1e-6, r_max=10.0, n_grid=1000):
    """M200 from a log grid [r_min, r_max] with n_grid points, or None if no r_delta
    crossing exists. Uses a grid sign-change bracket + brentq so it is robust as the
    inner cutoff is varied (fsolve from a fixed x0 is not)."""
    r_vals = np.logspace(np.log10(r_min), np.log10(r_max), n_grid)
    M_vals = _enclosed_mass_grid(fcn_i, params, r_vals)
    if not np.all(np.isfinite(M_vals)):
        return None
    M_interp = lambda r: np.interp(r, r_vals, M_vals)
    # mean density minus target, on the grid; r200 is where it crosses + -> -
    with np.errstate(divide='ignore', invalid='ignore'):
        f_grid = M_vals / ((4.0 / 3.0) * np.pi * r_vals ** 3) - delta * rho_c
    sign = np.sign(f_grid)
    cross = np.where((sign[:-1] > 0) & (sign[1:] <= 0))[0]
    if cross.size == 0:
        return None
    i = cross[0]
    try:
        r200 = root_scalar(
            lambda r: M_interp(r) / ((4.0 / 3.0) * np.pi * r ** 3) - delta * rho_c,
            bracket=[r_vals[i], r_vals[i + 1]], method="brentq").root
    except Exception:
        return None
    M200 = (4.0 / 3.0) * np.pi * r200 ** 3 * (delta * rho_c)
    if not np.isfinite(M200) or M200 <= 0:
        return None
    return float(M200)


def find_converged_r_min(fcn_i, params, delta, rho_c, r_max=10.0, n_grid=1000,
                          r_min_start=1e-1, shrink_factor=10.0, r_min_floor=1e-20,
                          tol=0.05, max_steps=25, min_confirm=2):
    """Find the smallest r_min (down to r_min_floor) below which M200 stops changing.

    Generic, function-agnostic replacement for a fixed r_min=1e-6: that's too shallow
    whenever a function's natural inner scale sits below it (NFW's a1 as low as ~1e-11,
    but equally e.g. a0 in 1/(a0+x**3) -- WHICH parameter controls the transition depends
    on the function, so it can't be hardcoded by name/index the way the NFW-specific fix
    did). Treats r_min purely as a numerical-convergence question, not tied to any named
    parameter.

    IMPORTANT: does NOT stop at the first pair of adjacent shrinks that happen to agree.
    A single lucky pairwise match is not real evidence of convergence -- a function with
    two separated scales (e.g. a0/((a1+x)^2*(a2+x)) with a1 >> a2), or even a single log-
    growth curve with an inflection, can show a false "shoulder": one decade where M200
    barely moves, then resumes changing once you cross a second, deeper scale. Verified
    empirically: a sum of two NFW-like cusps at very different scales gave a 0.0497 dex
    pairwise gap (just under a 0.05 tol) while M200 was still visibly changing (~12%/decade)
    and the fit collapsed entirely one step deeper. So instead: evaluate the WHOLE geometric
    sequence down to r_min_floor, anchor on the deepest point that gave a valid M200, and
    require at least min_confirm CONSECUTIVE shallower points to agree with that same fixed
    anchor (not with each other pairwise, which would let a slow drift sneak through) before
    trusting the region as converged.

    Uses ONE representative parameter vector (e.g. the median posterior sample) -- same
    cheap compromise as the rest of this module's robustness checks, not exact per-sample."""
    r_mins = []
    r = r_min_start
    while r >= r_min_floor and len(r_mins) <= max_steps:
        r_mins.append(r)
        r /= shrink_factor
    if r_mins[-1] > r_min_floor:
        r_mins.append(r_min_floor)

    pts = []
    for rm in r_mins:
        m = _m200_on_grid(fcn_i, params, delta, rho_c, r_min=rm, r_max=r_max, n_grid=n_grid)
        if m is not None and m > 0:
            pts.append((rm, m))
    if not pts:
        return float(r_min_floor), False
    pts.sort(key=lambda t: t[0])   # ascending r_min: index 0 = deepest valid point (anchor)

    anchor_r, anchor_m = pts[0]
    log_anchor = np.log10(anchor_m)
    n_confirmed = 0
    r_min_final = anchor_r
    for r, m in pts[1:]:
        if abs(np.log10(m) - log_anchor) < tol:
            n_confirmed += 1
            r_min_final = r
        else:
            break   # first disagreement with the anchor ends the confirmed region
    converged = n_confirmed >= min_confirm
    return float(r_min_final if converged else anchor_r), converged


def deepen_r_min(fcn_i, params, delta, rho_c, r_start=1e-6, step=100.0, tol=0.01, r_floor=1e-20,
                 n_confirm=2, points_per_decade=150, r_max=10.0):
    """Inner integration limit for M200, deepening until the integral has converged.

    Start at r_start (1e-6 Mpc, 5 decades inside the innermost CLASH data point) and go
    deeper by `step` (1e-6, 1e-8, 1e-10, ...) while M200 still changes. Converged when the
    last `n_confirm` consecutive steps all change log10 M200 by < tol; the DEEPEST of those
    points is used. Two steps, not one: a profile like rho ~ r^-3 gains the same mass per
    decade forever (M ~ ln r), so a single pair of neighbours can agree although the
    integral never converges (the "false shoulder" in find_converged_r_min's docstring).
    The grid keeps `points_per_decade` (n_grid grows as r_min shrinks). If a deeper limit
    gives no valid M200 (e.g. |a0|**(1/x) overflows at tiny x) or r_floor is reached first,
    the deepest valid point is returned with converged=False.
    Returns (r_min, n_grid, converged, {r_min: M200})."""
    def n_grid_for(rm):
        return int(np.ceil(points_per_decade * np.log10(r_max / rm))) + 1

    seq = {}
    rm, ok_run = r_start, 0
    while rm >= r_floor:
        m = _m200_on_grid(fcn_i, params, delta, rho_c, r_min=rm, r_max=r_max, n_grid=n_grid_for(rm))
        if m is None or not np.isfinite(m) or m <= 0:
            break
        if seq:
            prev = seq[min(seq)]
            ok_run = ok_run + 1 if abs(np.log10(m) - np.log10(prev)) < tol else 0
        seq[rm] = m
        if ok_run >= n_confirm:
            return rm, n_grid_for(rm), True, seq
        rm /= step
    if not seq:
        return r_start, n_grid_for(r_start), False, seq
    deepest = min(seq)
    return deepest, n_grid_for(deepest), False, seq


def extrapolation_fraction(fcn_i, params, delta, rho_c, r_min, R_data_min, r_max=10.0, n_grid=1000):
    """What fraction of M200 sits below the innermost DATA radius R_data_min?

    Function-agnostic (just calls _enclosed_mass_grid/_m200_on_grid, which take any
    fcn_i/params). Answers the real "trust this mass or not" question directly: is M200
    mostly built from radii the WL data actually probed, or mostly extrapolation of the
    fitted shape below the data? Independent of whether r_min itself has converged --
    even a numerically well-converged M200 can be almost entirely extrapolated if the
    function's scale sits below the data. NaN if
    M200 has no crossing."""
    params = np.asarray(params, dtype=float)
    r_vals = np.logspace(np.log10(r_min), np.log10(r_max), n_grid)
    M_vals = _enclosed_mass_grid(fcn_i, params, r_vals)
    if not np.all(np.isfinite(M_vals)):
        return np.nan
    M200 = _m200_on_grid(fcn_i, params, delta, rho_c, r_min=r_min, r_max=r_max, n_grid=n_grid)
    if M200 is None or not np.isfinite(M200) or M200 <= 0:
        return np.nan
    M_at_Rmin_data = float(np.interp(R_data_min, r_vals, M_vals))
    return M_at_Rmin_data / M200


def m200_robustness(fcn_i, params, z, delta=200,
                    inner_cutoffs=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1),
                    grid_sizes=(1000, 5000, 20000), r_max=10.0,
                    cutoff_tol=0.1, grid_tol=0.05):
    """Is M200 a real measurement or an extrapolation/numerics artifact?

    (1) Vary the *inner integration cutoff*: a scale-free / cusped profile (e.g. a
        pure r^-3 power law) accumulates most of its mass below the innermost data
        radius, so M200 moves a lot as r_min changes -> large cutoff_dex_shift.
    (2) Vary the *grid resolution* at fixed cutoff: catches genuine numerical error
        (a coarse trapezoid under-resolving a steep cusp) -> grid_dex_shift.

    Returns dex shifts (max-min of log10 M200) and a mass_robust flag. A profile is
    trustworthy for M200 only if it is stable under both."""
    params = np.asarray(params, dtype=float)
    rho_c = _rho_crit_Msun_Mpc3(z)

    m_by_cut = {}
    for rmin in inner_cutoffs:
        m = _m200_on_grid(fcn_i, params, delta, rho_c, r_min=rmin, r_max=r_max, n_grid=1000)
        if m is not None:
            m_by_cut[float(rmin)] = m
    cut_logs = [np.log10(m) for m in m_by_cut.values()]
    cutoff_dex_shift = float(max(cut_logs) - min(cut_logs)) if len(cut_logs) >= 2 else np.nan

    m_by_grid = {}
    for n in grid_sizes:
        m = _m200_on_grid(fcn_i, params, delta, rho_c, r_min=inner_cutoffs[0], r_max=r_max, n_grid=n)
        if m is not None:
            m_by_grid[int(n)] = m
    grid_logs = [np.log10(m) for m in m_by_grid.values()]
    grid_dex_shift = float(max(grid_logs) - min(grid_logs)) if len(grid_logs) >= 2 else np.nan

    mass_robust = bool(np.isfinite(cutoff_dex_shift) and cutoff_dex_shift < cutoff_tol and
                       np.isfinite(grid_dex_shift) and grid_dex_shift < grid_tol)
    return {
        'M200_by_cutoff': m_by_cut,
        'cutoff_dex_shift': cutoff_dex_shift,
        'M200_by_ngrid': m_by_grid,
        'grid_dex_shift': grid_dex_shift,
        'mass_robust': mass_robust,
    }


def make_M200_batch(eq_numpy, k, delta=200, r_min=1e-6, r_max=10.0, n_grid=1000):
    """Vectorized M200/r200/c01/r01 for many parameter samples at once (k >= 1).

    Returns a jitted fn(P, rho_c) with P of shape (N, k) -> (M200, r200, c01, r01), each
    shape (N,), NaN where the profile has no r_delta crossing. This replaces the per-sample
    SciPy root-solve in get_M_delta_2 with a single grid computation: it agrees with
    get_M_delta_2 to ~2e-4 relative (grid-crossing interpolation vs brentq on the same
    1000-point log grid) and is ~1000x faster over a full MCMC sample set.
    """
    r = jnp.asarray(np.logspace(np.log10(r_min), np.log10(r_max), n_grid))
    logr = jnp.log(r); dr = jnp.diff(r); r3 = (4.0 / 3.0) * jnp.pi * r ** 3

    def rho_one(p):
        return eq_numpy(r, *[p[j] for j in range(k)]) * 1e12   # M_sun / Mpc^3

    @jit
    def batch(P, rho_c):
        rho = jax.vmap(rho_one)(P)                                     # (N, G)
        integ = 4 * jnp.pi * rho * r ** 2
        dM = 0.5 * (integ[:, 1:] + integ[:, :-1]) * dr
        M = jnp.concatenate([jnp.zeros((P.shape[0], 1)), jnp.cumsum(dM, axis=1)], axis=1)  # (N, G)
        # r200: mean enclosed density crosses delta*rho_c from above -> below
        f = M / r3 - delta * rho_c
        cross = (f[:, :-1] > 0) & (f[:, 1:] <= 0)
        has = jnp.any(cross, axis=1)
        i = jnp.argmax(cross, axis=1)
        f0 = jnp.take_along_axis(f, i[:, None], 1)[:, 0]
        f1 = jnp.take_along_axis(f, (i + 1)[:, None], 1)[:, 0]
        r200 = jnp.exp(logr[i] + (f0 / (f0 - f1)) * (logr[i + 1] - logr[i]))
        M200 = (4.0 / 3.0) * jnp.pi * r200 ** 3 * (delta * rho_c)
        # r01: enclosed mass first reaches 0.1 * M200
        g = M - (0.1 * M200)[:, None]
        cross2 = (g[:, :-1] <= 0) & (g[:, 1:] > 0)
        has2 = jnp.any(cross2, axis=1)
        j = jnp.argmax(cross2, axis=1)
        g0 = jnp.take_along_axis(g, j[:, None], 1)[:, 0]
        g1 = jnp.take_along_axis(g, (j + 1)[:, None], 1)[:, 0]
        r01 = jnp.exp(logr[j] + (-g0 / (g1 - g0)) * (logr[j + 1] - logr[j]))
        M200 = jnp.where(has, M200, jnp.nan)
        r200 = jnp.where(has, r200, jnp.nan)
        r01 = jnp.where(has & has2, r01, jnp.nan)
        return M200, r200, r200 / r01, r01
    return batch


def get_M_delta_2(delta, fcn_i, params_uncertainties, z, k, tol=1e-2):

    params = params_uncertainties[:k]
    uncertainties = params_uncertainties[k:]
    # Constants
    G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
    H0 = 70.0 * 1e3 / (3.086e22)  # Hubble constant in s^-1 (H0 = 70 km/s/Mpc)

    # Define critical density at redshift z
    def rho_crit(z=0):
        H_z = H0 * np.sqrt(0.27 * (1 + z)**3 + 0.73)  # Flat LCDM, Umetsu 2014 (Om=0.27, OL=0.73)
        rho_crit_si = (3 * H_z**2) / (8 * np.pi * G)  # Critical density in kg/m³
        # conversion_factor = 1.477e37  # Convert kg/m³ to M_sun/Mpc³
        M_sun = 1.98847e30       # kg
        Mpc = 3.085677581e22     # m
        conversion_factor = (Mpc**3) / M_sun  # Convert kg/m³ to M_sun/Mpc³
        return rho_crit_si * conversion_factor  # Critical density in M_sun/Mpc³

    def make_rho_profile(fcn_i):
        @jit
        def rho_profile(r, params):
            # print(params)
            return fcn_i(r, *params) * 1e12  # Ensure returns M_sun/Mpc^3
        return rho_profile
    
    def make_mass_enclosed_grid(rho_profile):
        @jit
        def mass_enclosed_grid(r_vals, params):
            rho_vals = rho_profile(r_vals, params)
            integrand = 4 * jnp.pi * rho_vals * r_vals**2
            # dr = r_vals[1] - r_vals[0]
            # dr = jnp.diff(r_vals, prepend=0)
            # return jnp.cumsum(integrand) * dr
            mass_cumulative = jnp.cumsum(
            0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(r_vals)
            )
            # prepend zero mass for r=0
            mass_cumulative = jnp.concatenate([jnp.array([0.0]), mass_cumulative])
            return mass_cumulative
        return mass_enclosed_grid

    
    # r_vals = jnp.linspace(1e-6, 5.0, 1000)  # Mpc
    #do it in log
    r_vals = np.logspace(-6, 1, 1000)  # from 0.000001 to 10 Mpc
    rho_profile = make_rho_profile(fcn_i)
    mass_enclosed_grid = make_mass_enclosed_grid(rho_profile)
    M_vals = mass_enclosed_grid(r_vals, params)
    #print(f"Mass values: {M_vals}")
    # M_vals = mass_enclosed_grid(fcn_i, r_vals, params)

    # M_interp = interp1d(r_vals, np.array(M_vals), kind='cubic', bounds_error=False, fill_value='extrapolate')
    M_interp = lambda r: jnp.interp(r, r_vals, M_vals)

    rho_c = rho_crit(z)
    # print(rho_crit(0.5))

    # print(f"Critical density at z=0: {rho_c:.3e} M_sun/Mpc^3")

    def to_solve(r):
        M_r = M_interp(r)
        rho_mean = M_r / ((4/3) * np.pi * r**3)
        return rho_mean - delta * rho_c

    def safe_root_solve(func, bracket=None, x0=1.0, tol=1e-2,
                    check_func=None, target_value=None):
        # def check_root(r, rho_mean, rho_target, tol=1e-2):
        #     return np.abs(rho_mean(r) - rho_target) / rho_target < tol
        def check_root(r):
            if check_func is None or target_value is None:
                # fallback: check func(r) ~ 0 directly
                return np.isclose(func(r), 0, atol=tol*abs(target_value) if target_value else tol)
            return np.abs(check_func(r) - target_value) / target_value < tol
        
        if bracket is not None:
            if np.sign(func(bracket[0])) != np.sign(func(bracket[1])):
                try:
                    sol = root_scalar(func, bracket=bracket, method="brentq")
                    #print('brentq r200', sol.root, func(sol.root))
                    if check_root(sol.root):
                        #print('Succed')
                        return sol.root
                    
                except Exception as e:
                    #print(f"Warning: root finding with brentq failed with error: {e}")
                    pass
        # fallback
        r200 = fsolve(func, x0=x0)[0]
        #print('fsolve r200', r200, func(r200))
        if check_root(r200):

            return r200
        #print('HERE')
        return None
    
   
    r200 = safe_root_solve(
        to_solve, bracket=[1e-6, 6], x0=1e-2,
        check_func=lambda r: M_interp(r) / ((4/3) * np.pi * r**3),
        target_value=delta * rho_c, tol=1e-2
    )
    if r200 is None:
        # print("Warning: r200 root finding failed for func {fcn_i}")
        return None
    # # M200 = M_interp(r200)
    M200 = (4/3) * np.pi * r200**3 * (delta * rho_c)

    # #Calculate the concentration

    # # ---- Compute r0.1 for new concentration ----
    target_mass = 0.1 * M200
    def mass_fraction_eq(r):
        return M_interp(r) - target_mass
    

    # r01 = safe_root_solve(mass_fraction_eq, bracket=[r_vals[0], r200], x0=r200/10)
    r01 = safe_root_solve(
        lambda r: M_interp(r) - target_mass,
        bracket=[r_vals[0], r200], x0=r200/10,
        check_func=M_interp, target_value=target_mass, tol=1e-2
    )
    if r01 is None:
        print("Warning: r0.1 root finding failed.")
        return None
    

    c01 = r200 / r01

    return M200, r200, c01, r01

#-----------------------------------------MCMC----------------------------------
#get mcmc samples

def numerical_grad(f, params, eps=1e-6):
    """Finite-difference gradient for a scalar-output function."""
    params = jnp.atleast_1d(params)
    grad = []
    for i in range(len(params)):
        params_plus = params.at[i].add(eps)
        params_minus = params.at[i].add(-eps)
        f_plus = f(params_plus)
        f_minus = f(params_minus)
        grad_i = (f_plus - f_minus) / (2 * eps)
        grad.append(grad_i)
    return jnp.array(grad)

def wrap_with_numerical_grad(f):
    """Wrap f so that it provides numerical gradients for NUTS."""
    @jax.custom_jvp
    def f_wrap(params):
        return f(params)
    
    @f_wrap.defjvp
    def f_jvp(primals, tangents):
        params, = primals
        tangent, = tangents
        val = f(params)
        grad = numerical_grad(f, params)
        return val, jnp.dot(grad, tangent)
    
    return f_wrap
def model(chi2_fcn, xvar, yvar, yerr, nparam, signs, params, delta, max_vals=None, min_vals=None, use_numerical_grad = False):

    p = []

    for i in range(nparam):
        min_val_log = min_vals[i]
        max_val_log = max_vals[i]
        ai = numpyro.sample(f'log_a{i}', dist.Uniform(min_val_log, max_val_log))
        #using a dist improper uniform distribution
        # ai = numpyro.sample(f'log_a{i}', dist.ImproperUniform(dist.constraints.real, (), event_shape=())) 
        p.append(ai)

    def negloglike(par, *args, signs=None):
        val, g = chi2_fcn(par, *args, signs)
        return val, g

    # negloglike, grad_nll = negloglike(p, xvar, yvar, yerr, signs=signs)
    if use_numerical_grad:
        safe_chi2 = wrap_with_numerical_grad(lambda par: chi2_fcn(par, xvar, yvar, yerr, signs)[0])
        negloglike = safe_chi2(jnp.array(p))
    else:
        negloglike, grad_nll = negloglike(p, xvar, yvar, yerr, signs=signs)
    deterministic("loglike", negloglike)
    numpyro.factor('negloglike', - negloglike)

def run_mcmc(chi2_fcn, xvar, yvar, yerr, nparam, num_sigma, signs, params, delta, log_opt=True, use_numerical_grad = False):

    params_copy = np.copy(params)
    delta_copy = np.copy(delta)
    initial_values = {}
    if log_opt:
        # print('params:', params_copy, flush=True)
        # params_copy = [-1.32361339e-01, -9.99809130e-07]
        # signs = [-1, -1]
        signs[params_copy == 0] = 1
        params_copy[params_copy == 0.0] = -9.99809130e-07 # Avoid log(0

        # print('params_copy:', params_copy)
        delta_copy = delta_copy/ np.abs(params_copy)/ np.log(10)
        delta_copy[delta_copy == 0.0] = 3
        params_copy = np.log10(np.abs(params_copy))
        # delta_copy = np.log10(np.abs(delta_copy))
    else:
        #  params_copy[params_copy == 0.0] = 0
         delta_copy[delta_copy == 0.0] = 3

    for i in range(0, nparam):
                initial_values[f'log_a{i}'] = params_copy[i]

    #calcuate min and max values for the priors
    prior_width = num_sigma * delta_copy
    max_vals = []
    min_vals = []
    for i in range(0, nparam):
        log_a_centre = initial_values[f'log_a{i}']
        min_val_log = log_a_centre - prior_width[i]
        max_val_log = log_a_centre + prior_width[i]
        min_vals.append(min_val_log)
        max_vals.append(max_val_log)


    # print(params_copy)
    initial_params = np.array([initial_values[f'log_a{i}'] for i in range(nparam)])

    print('initial values:', initial_values)
    print('all_deltas:', delta_copy)
    # print('prior width:', prior_width)
    # print('min vals:', min_vals)
    # print('max vals:', max_vals)

    kernel = NUTS(model, init_strategy = init_to_value(values = initial_values), target_accept_prob=0.95)
    # kernel = NUTS(model, init_strategy=init_to_uniform())
    # kernel = NUTS(model, init_strategy = init_to_median(num_samples = 1000))
    mcmc = MCMC(kernel, num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=2, progress_bar=False)  # CLASH: --num-warmup/--num-samples (default 500/2000 as before)
    chi2_val = chi2_fcn(initial_params, xvar, yvar, yerr, signs=signs)
    

    print('Initial chi2:', chi2_val)


    with numpyro.validation_enabled():
    # res = mcmc.run(init_rng_key, data)
        res = mcmc.run(jax.random.PRNGKey(0), chi2_fcn, xvar, yvar, yerr, nparam, signs, params_copy, delta_copy, max_vals=max_vals, min_vals=min_vals, use_numerical_grad=use_numerical_grad)

    #instead of printing this every time, save to a log file and check R stats
    mcmc.print_summary()

    return mcmc

def get_mcmc_samples(fn, params, delta, num_sigma, likelihood, log_opt=True, use_numerical_grad = False):
    fcn_i = fn.replace('\'', '')

    max_param = 4
    k = simplifier.count_params([fcn_i], max_param)[0]


    fcn_i, eq= likelihood.run_sympify(fcn_i)

    n_fun_params = k
    n_extra = 0

    if n_fun_params == 0 and n_extra == 0:
        eq_numpy = sympy.lambdify([x], eq, modules=["jax"])
    elif n_fun_params == 0 and n_extra > 0:
            rho0, rs = sympy.symbols("rho0 rs", real=True)
            eq_numpy = sympy.lambdify([x, rho0, rs], eq, modules=["jax"])
    elif n_fun_params > 1:
        all_a = ' '.join([f'a{i}' for i in range(n_fun_params)])
        all_a = list(sympy.symbols(all_a, real=True))
        if n_extra>0:
            # print('HERE')
            all_a += sympy.symbols("rho0 rs", real=True)
        eq_numpy = sympy.lambdify([x] + all_a, eq, modules=["jax"])
    elif n_fun_params == 1:
        if n_extra>0:
            rho0, rs = sympy.symbols("rho0 rs", real=True)
            eq_numpy = sympy.lambdify([x, a0, rho0, rs], eq, modules=["jax"])
        else:
            eq_numpy = sympy.lambdify([x, a0], eq, modules=["jax"])

    # print('eq:', eq)
    loss_template = likelihood.get_loss(eq_numpy)
    chi2_fcn = likelihood.get_wrapped_like(loss_template)

    nparams = n_fun_params + n_extra
    #get signs from the signs of the params
    if log_opt:
        signs = np.sign(params)[:n_fun_params]
    else:
        signs = None

    # print('params', params)
    params = np.array(params[:n_fun_params])
    delta = np.array(delta[:n_fun_params])
    mcmc = run_mcmc(chi2_fcn, likelihood.xvar, likelihood.yvar, likelihood.yerr, nparams, num_sigma, signs = signs, params = params, delta=delta, log_opt=log_opt, use_numerical_grad = use_numerical_grad)
    sampled_params = mcmc.get_samples()
    loglike = sampled_params.pop("loglike")
    posterior_samples = mcmc.get_samples(group_by_chain=True)


    # Compute R-hat (returns a dict with parameter names as keys)
    rhat_threshold = 1.01
    rhat_values = {kk: float(gelman_rubin(vv))
                   for kk, vv in posterior_samples.items() if kk != 'loglike'}
    max_rhat = max(rhat_values.values()) if rhat_values else np.nan

    # Report convergence per parameter (R-hat > threshold is bad)
    bad_rhat = {kk: v for kk, v in rhat_values.items() if v > rhat_threshold}
    if bad_rhat:
        print(f"WARNING: poor convergence (R-hat > {rhat_threshold}):")
        for kk, v in bad_rhat.items():
            print(f"  {kk}: R-hat = {v:.3f}")
    else:
        print(f"All parameters converged (R-hat < {rhat_threshold}), max R-hat = {max_rhat:.3f}")

    # plt.figure(figsize=(10, 10))
    # corner.corner(sampled_params, labels=['a0', 'a1'], truths=np.log10(np.abs(params)), show_titles=True, title_kwargs={"fontsize": 12}, color='blue', smooth=True, smooth1d=True)
    # plt.show()


    #plot the trace plots
    # idata = az.from_numpyro(mcmc)
    # az.plot_trace(idata, var_names=[f'log_a{i}' for i in range(nparams)], compact=True)
    if log_opt:
        for i in range(0, n_fun_params):
            sampled_params[f'log_a{i}'] = 10**(sampled_params[f'log_a{i}']) * signs[i]

    # plot in physical parameter space (after the log -> physical back-transform above)
    # plt.figure(figsize=(10, 10))

    # print('params', np.log10(np.abs(params)))



    # print(sampled_params)
    param_names = [f'log_a{i}' for i in range(nparams)]
    sampled_params = np.column_stack([sampled_params[name] for name in param_names])

    
    # sampled_params = np.array([sampled_params['log_a0'], sampled_params['log_a1']]).T

    return sampled_params, params, chi2_fcn, eq_numpy, likelihood, max_rhat


#-----------------------------------------FUNC----------------------------------
def get_eq_numpy(fn, likelihood):
    fcn_i = fn.replace('\'', '')

    max_param = 4
    k = simplifier.count_params([fcn_i], max_param)[0]


    fcn_i, eq= likelihood.run_sympify(fcn_i)

    
    n_fun_params = k
    n_extra = 0

    if n_fun_params == 0 and n_extra == 0:
        eq_numpy = sympy.lambdify([x], eq, modules=["jax"])
    elif n_fun_params == 0 and n_extra > 0:
            rho0, rs = sympy.symbols("rho0 rs", real=True)
            eq_numpy = sympy.lambdify([x, rho0, rs], eq, modules=["jax"])
    elif n_fun_params > 1:
        all_a = ' '.join([f'a{i}' for i in range(n_fun_params)])
        all_a = list(sympy.symbols(all_a, real=True))
        if n_extra>0:
            # print('HERE')
            all_a += sympy.symbols("rho0 rs", real=True)
        eq_numpy = sympy.lambdify([x] + all_a, eq, modules=["jax"])
    elif n_fun_params == 1:
        if n_extra>0:
            rho0, rs = sympy.symbols("rho0 rs", real=True)
            eq_numpy = sympy.lambdify([x, a0, rho0, rs], eq, modules=["jax"])
        else:
            eq_numpy = sympy.lambdify([x, a0], eq, modules=["jax"])

    return eq_numpy, k

#----------------------------------READ DATA----------------------------------
def read_data():
    file_best = f'{MASS_IN}/final_combined.txt'
    params_file = f'{MASS_IN}/all_params_combined.csv'

    # ---- READ BEST FUNCTIONS FILE ----
    # Columns: Rank | Function | DL | Prel | negloglike | codelen | ayfeyn | katz | ...
    # (index 0=Rank, 1=Function, ..., 7=katz). Data rows start at line index 2
    # (0=header, 1=dashed separator).
    with open(file_best, 'r') as f:
        lines_best = f.read().split('\n')[2:]
        lines_best = [line.split('|') for line in lines_best if line.strip()]

    rank = np.array([int(line[0]) for line in lines_best])
    fcn_list = [line[1].strip() for line in lines_best]
    DL = jnp.array([float(line[2].strip()) for line in lines_best])
    Prel = jnp.array([float(line[3].strip()) for line in lines_best])
    negloglike = jnp.array([float(line[4].strip()) for line in lines_best])
    codelen = jnp.array([float(line[5].strip()) for line in lines_best])
    ayfeyn = jnp.array([float(line[6].strip()) for line in lines_best])
    katz = jnp.array([float(line[7].strip()) for line in lines_best])

    # ---- READ PARAMS FILE ----
    with open(params_file, 'r') as f:
        reader = csv.DictReader(f)
        params_raw = list(reader)
        fieldnames = reader.fieldnames or []

    # detect all parameter/uncertainty columns present in the CSV
    param_cols = sorted(
        [c for c in fieldnames if c.startswith('a') and c[1:].isdigit()],
        key=lambda s: int(s[1:])
    )
    delta_cols = sorted(
        [c for c in fieldnames if c.startswith('d') and c[1:].isdigit()],
        key=lambda s: int(s[1:])
    )

    n_param_cols = min(len(param_cols), len(delta_cols))

    cluster_indices = sorted({int(row['ClusterIndex']) for row in params_raw})
    num_clusters = max(cluster_indices) + 1

    unique_funcs = sorted({row['Function'] for row in params_raw})
    params_list = []
    delta_list = []

    for func in unique_funcs:
        func_rows = [r for r in params_raw if r['Function'] == func]
        func_params = np.zeros((num_clusters, n_param_cols))
        func_delta = np.zeros((num_clusters, n_param_cols))

        for r in func_rows:
            idx = int(r['ClusterIndex'])
            for j in range(n_param_cols):
                av = r.get(param_cols[j], '')
                dv = r.get(delta_cols[j], '')
                if av not in ('', 'nan', 'NaN'):
                    func_params[idx, j] = float(av)
                if dv not in ('', 'nan', 'NaN'):
                    func_delta[idx, j] = float(dv)

        params_list.append(func_params)
        delta_list.append(func_delta)

    sorted_indices = np.argsort(DL)
    fcn_list = np.array([fcn_list[i] for i in sorted_indices])
    DL = DL[sorted_indices]
    Prel = Prel[sorted_indices]
    negloglike = negloglike[sorted_indices]
    codelen = codelen[sorted_indices]
    ayfeyn = ayfeyn[sorted_indices]
    katz = katz[sorted_indices]

    max_DL_diff = 5000
    good_mask = (DL - DL[0]) <= max_DL_diff

    DL = DL[good_mask]
    fcn_list = fcn_list[good_mask]
    negloglike = negloglike[good_mask]
    Prel = Prel[good_mask]

    Prel_DL = DL - DL[0]
    Prel = np.exp(-Prel_DL)
    Prel /= np.sum(Prel)

    results = []
    for i, func in enumerate(fcn_list):
        func_idx = unique_funcs.index(func)
        results.append({
            "function": func,
            "DL": float(DL[i]),
            "Prel": float(Prel[i]),
            "negloglike": float(negloglike[i]),
            "codelen": float(codelen[i]),
            "ayfeyn": float(ayfeyn[i]),
            "katz": float(katz[i]),
            "params": params_list[func_idx],
            "delta": delta_list[func_idx],
        })

    print(f"Loaded {len(results)} unique functions.")
    return results


#----------------------------------PLOT M200 HISTOGRAMS----------------------------------
def plot_M200_histograms(cluster_name, mass_dir=None):
    """Read the cached mass_results_cluster_<name>.npz and (re)generate one M200
    histogram per function. Decoupled from the (slow) mass computation so plots
    can be regenerated instantly."""
    mass_dir = mass_dir or MASS_OUT
    mass_file = f'{mass_dir}/mass_results_cluster_{cluster_name}.npz'
    if not os.path.exists(mass_file):
        print(f"plot_M200_histograms: no mass file for {cluster_name} ({mass_file})")
        return

    data = np.load(mass_file, allow_pickle=True)
    mass_samples_by_func = data['mass_samples_by_func']
    os.makedirs(mass_dir, exist_ok=True)

    n_plotted = 0
    for func_result in mass_samples_by_func:
        fcn_str = func_result.get('func', '?')
        function_index = func_result.get('function_index', -1)
        m200_arr = np.asarray(func_result.get('M200_samples', []), dtype=float)
        m200_valid = m200_arr[np.isfinite(m200_arr)]
        if m200_valid.size == 0:
            continue

        max_rhat = func_result.get('max_rhat', np.nan)
        mean_mass = np.mean(m200_valid)
        median_mass = np.median(m200_valid)
        print(f"[M200] {fcn_str}: mean={mean_mass:.3e} M_sun, median={median_mass:.3e} M_sun")

        try:
            plt.figure(figsize=(8, 6))
            plt.hist(np.log10(m200_valid), bins=30, color='skyblue', edgecolor='black', alpha=0.7)
            plt.axvline(np.log10(median_mass), color='k', ls='--',
                        label=f'median={median_mass:.2e}')
            plt.xlabel('log10(M200) [M_sun]', fontsize=14)
            plt.ylabel('Number of Samples', fontsize=14)
            plt.title(f'{cluster_name} | {fcn_str} | max R-hat={max_rhat:.3f}')
            plt.legend(fontsize=10)
            plt.tight_layout()
            hist_path = f'{mass_dir}/M200_hist_{cluster_name}_func{function_index}.png'
            plt.savefig(hist_path, dpi=120)
            plt.close()
            n_plotted += 1
        except Exception as e:
            print(f"   (M200 histogram failed for {fcn_str}: {e})")
    print(f"plot_M200_histograms: saved {n_plotted} histograms for {cluster_name}")


# ----------------------------------MAIN----------------------------------
# Set to True to force re-running the MCMC even if a cached .npz exists.
# Leave False to reuse cached MCMC and only recompute masses/plots.
force_rerun_mcmc = True
import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument('--clusters', default=None, help='comma-separated cluster names (default: all)')
_ap.add_argument('--no-mcmc-rerun', action='store_true', help='reuse cached MCMC samples')
_ap.add_argument('--rerun-bad-rhat', action='store_true',
                 help='with --fill-missing: also rerun the MCMC of functions whose max R-hat > 1.01')
_ap.add_argument('--num-warmup', type=int, default=500)
_ap.add_argument('--num-samples', type=int, default=2000)
_ap.add_argument('--fill-missing', action='store_true',
                 help='reuse cached MCMC samples; rerun the MCMC only for functions without samples')
_args, _ = _ap.parse_known_args()
if _args.no_mcmc_rerun:
    force_rerun_mcmc = False
NUM_WARMUP, NUM_SAMPLES = _args.num_warmup, _args.num_samples
MASS_IN = _os.path.join(_HERE, 'results_final', 'masses', 'inputs')     # FINAL results (make_mass_inputs_final.py)
MASS_OUT = _os.path.join(_HERE, 'results_final', 'masses', 'esr')
DATA_DIR = _os.path.join(_HERE, '..', 'data', 'CLASH_fixed_cosmo')
REDSHIFTS = _os.path.join(_HERE, 'cluster_redshifts.txt')
NUM_POINTS = 5000
_os.makedirs(MASS_OUT, exist_ok=True)
# Set to True to force re-running the (slow) M200 sample loop even if a cached
# mass_results_cluster_*.npz exists. Leave False to skip it entirely and only re-plot.
force_rerun_mass = True

# Set up MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

#read clusters
names_all_clusters = _os.path.join(_HERE, 'cluster_names.txt')
# Load the names of all clusters
with open(names_all_clusters) as f:
    names = f.read().splitlines()

redshifts_file = REDSHIFTS
with open(redshifts_file) as f:
    lines = f.read().splitlines()

# matched by cluster NAME (the redshift file need not be in cluster_names.txt order)
_z_by_name = {}
for line in lines:
    parts = line.split()
    if len(parts) >= 2 and not parts[0].startswith('#'):
        _z_by_name[parts[0]] = float(parts[1])
galaxy_redshifts = [_z_by_name[n] for n in names]

basis_functions = [["x", "a"], ["inv", "abs", "log", "exp", "re", "im"], ["+", "*", "-", "/", "pow"]]

#limit to first 20 clusters for testing
#names = names[20:]
names_to_do = names if _args.clusters is None else [n for n in names if n in _args.clusters.split(',')]
total_num_clusters = len(names_to_do)

#separate clusters in cores
clusters_per_core = total_num_clusters // size
remainder = total_num_clusters % size
if rank < remainder:
    start_index = rank * (clusters_per_core + 1)
    end_index = start_index + clusters_per_core + 1
else:
    start_index = rank * clusters_per_core + remainder
    end_index = start_index + clusters_per_core
clusters_for_this_core = names_to_do[start_index:end_index]

if rank == 0:
    results = read_data()
else:
    results = None
# Broadcast results to all cores
results = comm.bcast(results, root=0)

funcs = [res['function'] for res in results]
DL = jnp.array([res['DL'] for res in results])
Prel = jnp.array([res['Prel'] for res in results])
#params = [np.array([[p['a0'], p['a1']] for p in res['params']]) for res in results]
#delta  = [np.array([[p['d0'], p['d1']] for p in res['params']]) for res in results]

#find the number of fucntions until prel sum is 0.99
cumulative_prel = np.cumsum(Prel)
num_funcs_99 = np.searchsorted(cumulative_prel, 0.9999) + 1
print(f"Number of functions to reach 99.99% of total Prel: {num_funcs_99}")

#params = np.array([[p['a0'], p['a1']] for res in results for p in res['params']])
#delta = np.array([[d['d0'], d['d1']] for res in results for d in res['params']])
for i, cluster_name in enumerate(clusters_for_this_core):
    print(f"Core {rank} processing cluster {cluster_name} ({i+1}/{len(clusters_for_this_core)})")

    #read data
    z = galaxy_redshifts[names.index(cluster_name)]

    likelihood = WLLikelihood(f'{DATA_DIR}/{cluster_name}_ESD.txt', f'{DATA_DIR}/{cluster_name}_cov_matrix.npy',
                              f'WL_CLASH{cluster_name}', data_dir=None, fn_set='core_maths',
                              integrator='sqrt', num_points=NUM_POINTS,
                              reduced_shear=False)   # plain Delta Sigma, as the fits this starts from
    # funcs, DL, Prel, params, delta, negloglike, comp = read_data(cluster_name)

    # Path to the cached MCMC results for this cluster
    output_file = f'{MASS_OUT}/mcmc_results_cluster_{cluster_name}.npz'

    # If cached MCMC exists (and we're not forcing a rerun), load it instead of
    # re-running NUTS. The expensive part is the MCMC; the mass loop below is cheap,
    # so this lets us iterate on the mass/plotting code without re-sampling.
    cached_by_func = {}
    if _args.fill_missing and os.path.exists(output_file):
        for _r in np.load(output_file, allow_pickle=True)['mcmc_results']:
            bad_rhat = _args.rerun_bad_rhat and not (float(_r.get('max_rhat', np.nan)) < 1.01)
            if _r.get('sampled_params') is not None and len(_r.get('sampled_params')) > 0 and not bad_rhat:
                cached_by_func[_r['func']] = _r
        print(f"Core {rank}: {cluster_name}: reusing cached MCMC for {len(cached_by_func)} functions")
    if (not force_rerun_mcmc) and (not _args.fill_missing) and os.path.exists(output_file):
        print(f"Core {rank}: loading cached MCMC results for {cluster_name} from {output_file}")
        mcmc_results = list(np.load(output_file, allow_pickle=True)['mcmc_results'])
        run_mcmc_this_cluster = False
    else:
        run_mcmc_this_cluster = True

    mcmc_results = mcmc_results if not run_mcmc_this_cluster else []
    sum_prel = 0
    #get samples for functions until sum_prel = 0.99
    for j in range(len(funcs)) if run_mcmc_this_cluster else []:
        if sum_prel < 0.9999 and Prel[j] > 0.0:
            sum_prel += Prel[j]
            fcn_str = funcs[j]
            if fcn_str in cached_by_func:
                mcmc_results.append(cached_by_func[fcn_str])
                continue
            #print(fcn_str)
            eq_numpy, k = get_eq_numpy(fcn_str, likelihood)
            print(f"Function {fcn_str} has {k} parameters.")
            if k == 0:
                print(f"Function {fcn_str} has 0 parameters, skipping MCMC...")
                result_dict = {
                'func': fcn_str,
                'params': np.array([]),
                'delta': np.array([]),
                'sampled_params': [np.array([])],
                'Prel': Prel[j],
                'function_index': j  # Add this to track which function it was
            }
                mcmc_results.append(result_dict)
                continue
            #print(i, k)
            #params_i = params[i, :k]
            #print(params_i)
            #uncertainties_i = delta[i, :k]
            cluster_idx = names.index(cluster_name)
            # print(cluster_idx)
            params_i = results[j]['params'][cluster_idx, :k]     
            uncertainties_i = results[j]['delta'][cluster_idx, :k]  # get first k uncertainties
            print('fcn', fcn_str, 'name', cluster_name, 'params', params_i, 'uncertainties', uncertainties_i)
            params_uncertainties = np.concatenate([params_i, uncertainties_i])

            mask = params_i == 0.0
            params_i[mask] = 1e-10
            uncertainties_i[mask] = 5*1e-10
            # a param snapped to 0 is replaced by +1e-10 (log-space MCMC); if that sign makes the
            # likelihood infinite, use the sign combination that is finite (same |value|, same Delta)
            if mask.any():
                import itertools as _it
                _loss = likelihood.get_loss(eq_numpy, value='evaluate')
                def _nll(pv):
                    try:
                        return float(_loss(jnp.asarray(pv, dtype=float), likelihood.xvar, likelihood.yvar, likelihood.L_factor))
                    except Exception:
                        return np.inf
                if not np.isfinite(_nll(params_i)):
                    for _signs in _it.product([1.0, -1.0], repeat=int(mask.sum())):
                        _p = params_i.copy()
                        _p[mask] = 1e-10 * np.array(_signs)
                        if np.isfinite(_nll(_p)):
                            print(f"  zero-pinned params of {fcn_str} start at {_p[mask]} (+1e-10 gives a non-finite likelihood)")
                            params_i = _p
                            break
            #print(f"Processing function {i}: {fcn_str} for cluster {cluster_name} with Prel={Prel[i]:.4f}")
            sampled_params = None
            max_rhat = np.nan
            try:
                sampled_params, params_mcmc, chi2_fcn, eq_numpy_mcmc, likelihood_mcmc, max_rhat = get_mcmc_samples(
                    fcn_str, params_i, uncertainties_i, num_sigma=5, likelihood=likelihood, log_opt=True, use_numerical_grad = False
                )
            except Exception as er:
                print(f"Error running MCMC for func {fcn_str}: {er} for cluster {cluster_name}")
                try:
                    sampled_params, params_mcmc, chi2_fcn, eq_numpy_mcmc, likelihood_mcmc, max_rhat = get_mcmc_samples(
                        fcn_str, params_i, uncertainties_i, num_sigma=5, likelihood=likelihood, log_opt=True, use_numerical_grad = True
                    )
                except Exception as e:
                    print(f"Second attempt failed for func {fcn_str}: {e} for cluster {cluster_name}")
                    #sampled_params = [np.array([])]

            # flag non-converged fits so they can be filtered downstream
            rhat_threshold = 1.01
            converged = bool(np.isfinite(max_rhat) and max_rhat < rhat_threshold)
            if sampled_params is not None and not converged:
                print(f"WARNING: func {fcn_str} for cluster {cluster_name} did NOT converge "
                      f"(max R-hat = {max_rhat:.3f}) -- treat its M200 with caution.")
            #print(sampled_params)
            result_dict = {
                'func': fcn_str,
                'params': params_i,
                'delta': uncertainties_i,
                'sampled_params': sampled_params,
                'Prel': Prel[j],
                'max_rhat': max_rhat,
                'converged': converged,
                'function_index': j  # Add this to track which function it was
            }
            
            mcmc_results.append(result_dict)

    # Save all results for this cluster to a single file (only if we re-ran the MCMC)
    if run_mcmc_this_cluster:
        np.savez_compressed(output_file, mcmc_results=mcmc_results)
        print(f"Core {rank} saved MCMC results for cluster {cluster_name} to {output_file}")

    #how cna I make it wait here until all cores are done before proceeding
    #comm.Barrier()

    # If the (slow) M200 results are already cached, skip the whole mass loop.
    output_file_mass = f'{MASS_OUT}/mass_results_cluster_{cluster_name}.npz'
    if (not force_rerun_mass) and os.path.exists(output_file_mass):
        print(f"Core {rank}: M200 results already exist for {cluster_name} "
              f"({output_file_mass}) -- skipping mass loop.")
        # still (re)generate histograms from the cached results
        plot_M200_histograms(cluster_name)
        continue

    #now calculate mass and all that for each
    all_masses = []
    all_weights = []
    mass_samples = []
    mass_samples_by_func = []
    r200_list = []
    c200_list = []

    for result in mcmc_results:
        masses = []
        fcn_str = result['func']
        print('Processing function:', fcn_str)
        eq_numpy, k = get_eq_numpy(fcn_str, likelihood)
        sampled_params = result['sampled_params']
        #print('sampled_params', sampled_params)
        Prel_i = result['Prel']
        function_index = result.get('function_index', -1)

        mass_func = []
        r200_func = []
        c01_func = []
        r01_func = []
        valid_samples = []
        if sampled_params is None or len(sampled_params) == 0:
            print(f"Skipping mass calculation for func {fcn_str}: No valid MCMC samples found.")
            # Still create a placeholder result so the output file is consistent
            func_result_dict = {
                'func': fcn_str, 'function_index': function_index, 'Prel': Prel_i,
                'original_params': result['params'], 'original_delta': result['delta'],
                'n_total_samples': 0, 'n_valid_samples': 0,
                'M200_samples': np.array([]), 'r200_samples': np.array([]),
                'c01_samples': np.array([]), 'r01_samples': np.array([]),
                'valid_mcmc_samples': np.array([])
            }
            mass_samples_by_func.append(func_result_dict)
            continue # Move to the next function in mcmc_results
        if k == 0:
            # No parameters, just evaluate once
            sampled_params = [np.array([])]
        
        # Compute M200/r200/c01/r01 for ALL samples at once (vectorized on the GPU/CPU
        # via jax). This replaces a per-sample scipy root-solve that re-JIT-compiled every
        # call (~300 ms/sample => ~1 h/function); the batch path is ~1000x faster and
        # matches the old masses to ~2e-4 relative. See make_M200_batch.
        total_samples = len(sampled_params)
        r_min_prod, r_min_converged = 1e-6, None    # placeholders for the k==0 (no-scale) case
        n_grid_prod, m200_by_rmin = 1000, {}
        if k == 0:
            # no free parameters: a single evaluation (keep the scalar path)
            mass_result = get_M_delta_2(200, eq_numpy, np.array([]), z, k)
            M200, r200, c01, r01 = mass_result if mass_result is not None else (np.nan,)*4
            mass_func = [M200]; r200_func = [r200]; c01_func = [c01]; r01_func = [r01]
            valid_samples = [sampled_params[0]] if np.isfinite(M200) else []
            masses = [M200] if np.isfinite(M200) else []
            all_masses.append(M200); all_weights.append(Prel_i)
        else:
            P = np.asarray([np.asarray(s, dtype=float)[:k] for s in sampled_params], dtype=float)
            rho_c = _rho_crit_Msun_Mpc3(z)

            # Inner cutoff: r_min = 1e-6 Mpc, deeper (1e-8, 1e-10, ...) until M200 stops
            # changing (deepen_r_min), at the median posterior sample. Replaces
            # find_converged_r_min, which used the LARGEST cutoff within 0.05 dex of the
            # deepest one and so could leave up to 0.05 dex of M200 out (always low).
            rep_params_for_rmin = np.median(P, axis=0)
            r_min_prod, n_grid_prod, r_min_converged, m200_by_rmin = deepen_r_min(
                eq_numpy, rep_params_for_rmin, 200, rho_c)

            batch = make_M200_batch(eq_numpy, k, r_min=r_min_prod, n_grid=n_grid_prod)
            M200_a, r200_a, c01_a, r01_a = (np.asarray(v) for v in
                                            batch(jnp.asarray(P), rho_c))
            mass_func = M200_a.tolist(); r200_func = r200_a.tolist()
            c01_func = c01_a.tolist(); r01_func = r01_a.tolist()
            finite = np.isfinite(M200_a)
            valid_samples = [sampled_params[i] for i in np.nonzero(finite)[0]]
            masses = M200_a[finite].tolist()
            all_masses.extend(M200_a.tolist())         # keeps NaNs, as the old loop did
            all_weights.extend([Prel_i] * total_samples)
        print(f"  Processed {total_samples}/{total_samples} samples (vectorized), "
              f"r_min={r_min_prod:.2e} (converged={r_min_converged})")

        if np.all(np.isnan(masses)):
            print(f"All M200 calculations failed for function {fcn_str} for cluster {cluster_name}")
        #print(masses)

        # -------- M200 diagnostic: does the parameter degeneracy propagate to the mass? --------
        max_rhat = result.get('max_rhat', np.nan)
        converged = result.get('converged', None)
        m200_arr = np.asarray(mass_func, dtype=float)
        m200_valid = m200_arr[np.isfinite(m200_arr)]
        m200_med = m200_frac_spread = m200_lo = m200_hi = np.nan
        if m200_valid.size > 0:
            m200_med = np.median(m200_valid)
            m200_std = np.std(m200_valid)
            # 16/84 percentiles -> robust fractional spread (avoids std blowing up on tails)
            m200_lo, m200_hi = np.percentile(m200_valid, [16, 84])
            m200_frac_spread = (m200_hi - m200_lo) / (2 * m200_med) if m200_med != 0 else np.nan
            print(f"[M200] func {fcn_str}: median={m200_med:.3e} Msun, "
                  f"std/median={m200_std/m200_med:.2f}, "
                  f"68%-spread/median={m200_frac_spread:.2f}, "
                  f"max_rhat={max_rhat:.3f}, valid={m200_valid.size}/{m200_arr.size}")
            if m200_frac_spread > 0.3:
                print(f"   -> WARNING: M200 poorly constrained for {fcn_str} "
                      f"(68% spread > 30% of median); parameter degeneracy is propagating to the mass.")
            # (histograms are plotted separately from the cached .npz, see plot_M200_histograms)

        # -------- M200 robustness: is the mass a measurement or an extrapolation artifact? --------
        # Two SEPARATE questions:
        # (1) Numerics: has the integral converged at r_min_prod? Tested against a decade
        #     deeper, both already below this function's own scale by construction of
        #     find_converged_r_min -- should read ~0 dex now, function-agnostically.
        # (2) Physics: even once converged, how much of M200 is built from radii the data
        #     never probed? -- frac_extrapolated, comparing against the innermost DATA
        #     radius. THIS is the real "trust this mass or not" signal; a function whose
        #     scale collapses below the data can be numerically perfectly converged and
        #     still ~100% extrapolated.
        cutoff_dex_shift = grid_dex_shift = np.nan
        mass_robust = None
        m200_by_cutoff = {}
        adaptive_cutoff_dex_shift = np.nan
        adaptive_converged = None
        R_min_data = float(np.min(np.asarray(likelihood.xvar)))
        frac_extrapolated = np.nan
        if k > 0 and len(valid_samples) > 0:
            rep_params = np.median(np.asarray(valid_samples, dtype=float), axis=0)[:k]
            try:
                # information only (the old fixed-cutoff spread, 1e-6 ... 1e-1 Mpc): it mixes
                # numerics with extrapolation, since 0.1 Mpc is already inside the data gap
                rob = m200_robustness(eq_numpy, rep_params, z, delta=200)
                cutoff_dex_shift = rob['cutoff_dex_shift']
                grid_dex_shift = rob['grid_dex_shift']
                m200_by_cutoff = rob['M200_by_cutoff']

                # (1) numerics: deepen_r_min converged at r_min_prod (2 steps within 0.01 dex)
                adaptive_converged = bool(r_min_converged)
                logs = [np.log10(m200_by_rmin[r]) for r in sorted(m200_by_rmin)[:3]]
                adaptive_cutoff_dex_shift = float(max(logs) - min(logs)) if len(logs) >= 2 else np.nan

                # (2) physics: fraction of M200 inside the innermost data radius
                rho_c = _rho_crit_Msun_Mpc3(z)
                frac_extrapolated = extrapolation_fraction(eq_numpy, rep_params, 200, rho_c, r_min_prod, R_min_data,
                                                           n_grid=n_grid_prod)
                data_constrained = bool(np.isfinite(frac_extrapolated) and frac_extrapolated <= 0.5)
                mass_robust = adaptive_converged and data_constrained

                verdict = 'ROBUST' if mass_robust else 'NOT robust'
                extrap_str = ('extrapolation-dominated' if np.isfinite(frac_extrapolated) and frac_extrapolated > 0.5
                              else 'data-constrained' if np.isfinite(frac_extrapolated) else 'undefined')
                print(f"[M200-robust] func {fcn_str}: -> {verdict} | r_min={r_min_prod:.0e} "
                      f"(converged={r_min_converged}, last steps {adaptive_cutoff_dex_shift:.4f} dex) | "
                      f"frac_extrapolated={frac_extrapolated:.2f} (R_min_data={R_min_data:.3g} Mpc) -> {extrap_str} | "
                      f"info: fixed-cutoff spread 1e-6..1e-1 = {cutoff_dex_shift:.3f} dex")
                if np.isfinite(frac_extrapolated) and frac_extrapolated > 0.5:
                    print(f"   -> WARNING: do NOT trust M200 for {fcn_str}; "
                          f"{frac_extrapolated*100:.0f}% of it sits below the innermost data radius.")
            except Exception as e:
                print(f"[M200-robust] func {fcn_str}: robustness test failed: {e}")

        func_result_dict = {
            'func': fcn_str,
            'function_index': function_index,
            'Prel': Prel_i,
            'max_rhat': max_rhat,
            'converged': converged,
            'original_params': result['params'],
            'original_delta': result['delta'],
            'n_total_samples': len(sampled_params),
            'n_valid_samples': len([m for m in mass_func if not np.isnan(m)]),

            # M200 summary diagnostics
            'M200_median': m200_med,
            'M200_16': m200_lo,
            'M200_84': m200_hi,
            'M200_frac_spread': m200_frac_spread,

            # (1) Numerics: has the integral converged at r_min_used? Function-agnostic --
            # should be True for every function now, regardless of which parameter (if any)
            # controls its inner scale.
            'r_min_used': r_min_prod,
            'n_grid_used': n_grid_prod,
            'M200_by_rmin': m200_by_rmin,                  # deepen_r_min sequence (median sample)
            'r_min_search_converged': r_min_converged,
            'cutoff_dex_shift': cutoff_dex_shift,          # info only: fixed cutoffs 1e-6 ... 1e-1
            'grid_dex_shift': grid_dex_shift,
            'mass_robust': mass_robust,                    # integral converged AND frac_extrapolated <= 0.5
            'M200_by_cutoff': m200_by_cutoff,
            'adaptive_cutoff_dex_shift': adaptive_cutoff_dex_shift,
            'adaptive_converged': adaptive_converged,
            # (2) Physics: how much of M200 is extrapolated below the data's own reach?
            # This is the real "trust this mass or not" signal -- NOT expected to be
            # uniformly good; a collapsed inner scale gives frac_extrapolated ~1 regardless
            # of numerical convergence.
            'R_min_data': R_min_data,
            'frac_extrapolated': frac_extrapolated,

            # Mass and structural parameters
            'M200_samples': np.array(mass_func),
            'r200_samples': np.array(r200_func),
            'c01_samples': np.array(c01_func),
            'r01_samples': np.array(r01_func),

            # Valid MCMC parameter samples (only those that gave valid masses)
            'valid_mcmc_samples': np.array(valid_samples) if valid_samples else np.array([])}
        
        #save mass samples for this function
        mass_samples_by_func.append(func_result_dict)
    
    #save this cluster results (output_file_mass defined above)
    os.makedirs(MASS_OUT, exist_ok=True)
    np.savez_compressed(output_file_mass, all_masses=np.array(all_masses), all_weights=np.array(all_weights), mass_samples_by_func=mass_samples_by_func)
    print(f"Core {rank} saved mass results for cluster {cluster_name} to {output_file_mass}")

    # generate the per-function M200 histograms from the just-saved results
    plot_M200_histograms(cluster_name)







