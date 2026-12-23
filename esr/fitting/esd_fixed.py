"""ExcessSurfaceDensity on a sqrt(r) grid, with validity checks; replaces esr/esd.py's ExcessSurfaceDensity.

1. Small-r collapse: the integrals are gridded uniformly in sqrt(r), which puts points near r = 0
   where steep profiles change fastest, while still covering out to R.
2. Large-r and near-R resolution: no seams or mixed spacings (they break the trapezoid rule's error
   cancellation for smooth profiles); plain sqrt(r) spacing with a large default num_points (5000).
3. Poles at the inner integration boundary: the density is probed at MIN_INTEGRATION_RADIUS and
   100*MIN_INTEGRATION_RADIUS; a ratio above POLE_GUARD_MAX_RATIO (1e8, local slope steeper than
   r^-4) is not a credible cusp and the evaluation returns inf.

No fixed grid is complete against an optimiser searching for narrow features; results are checked
against adaptive quadrature (quad_verify.py).

Drop-in replacement: same call signature as esr.esd.ExcessSurfaceDensity.calculate.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import numpy
from dataclasses import dataclass

MIN_INTEGRATION_RADIUS = 1e-6
MAX_INTEGRATION_RADIUS = 1e4

POLE_GUARD_MARGIN = 100.0        # probe radius = MARGIN * MIN_INTEGRATION_RADIUS
POLE_GUARD_MAX_RATIO = 1e8       # flag if rho(r_min)/rho(margin*r_min) exceeds this

DEFAULT_NUM_POINTS = 5000        # see item 2 above -- cost is ~flat vs N=500, so just
                                  # use enough points rather than a cleverer grid shape


def atleast_kd(array, k, append_dims=True):
    array = np.asarray(array)
    if append_dims:
        new_shape = array.shape + (1,) * (k - array.ndim)
    else:
        new_shape = (1,) * (k - array.ndim) + array.shape
    return array.reshape(new_shape)


def trapz_(arr, axis, dx=None):
    arr = np.moveaxis(arr, axis, 0)
    if dx is None:
        dx = np.ones(arr.shape[0])
    if dx.ndim > 1:
        dx = np.moveaxis(dx, axis, 0)
    dx = atleast_kd(dx, arr.ndim)
    arr = dx * arr
    return 0.5 * (arr[0, ...] + 2 * arr[1:-1, ...].sum(axis=0) + arr[-1, ...])


@dataclass
class ExcessSurfaceDensityFixed:
    radii: np.ndarray
    density_func: object
    num_points: int
    radial_axis_to_broadcast: object
    density_axis: object
    params: tuple
    use_clipping: bool = False

    def _pole_guard_ok(self):
        """Reject profiles whose steepness at the integration floor is not
        explicable by any credible power-law cusp -- see module docstring, item 3."""
        r_lo = np.asarray(MIN_INTEGRATION_RADIUS)
        r_hi = np.asarray(MIN_INTEGRATION_RADIUS * POLE_GUARD_MARGIN)
        rho_lo = np.abs(self.density_func(r_lo, *self.params))
        rho_hi = np.abs(self.density_func(r_hi, *self.params))
        ratio = rho_lo / np.maximum(rho_hi, 1e-300)
        bad = np.logical_or(
            ~np.isfinite(ratio),
            ratio > POLE_GUARD_MAX_RATIO,
        )
        return ~bad

    def check_density(self, rhos):
        below_threshold = np.any(rhos < -1e-8)
        has_infinite_values = np.any(np.isinf(rhos))
        has_nan_values = np.any(np.isnan(rhos))
        return np.logical_or(np.logical_or(below_threshold, has_infinite_values), has_nan_values)

    def _monotonicity_ok(self, rhos_first):
        """Reject profiles whose density increases anywhere as radius grows -- see
        module docstring, item 4. Real density profiles decline monotonically
        outward; an increase means a hidden bump or pole is sitting somewhere away
        from the origin (e.g. a mid-domain pole that never flips sign, so it trips
        neither the negative-density nor the infinite-value check -- verified blind
        spot). Free check: reuses the first-term density values
        already computed for the integral itself, no extra evaluations. MONOTONICITY_TOL
        allows for ordinary floating-point noise without flagging it as a real increase.
        """
        diffs = rhos_first[1:, ...] - rhos_first[:-1, ...]
        tol = MONOTONICITY_TOL * np.abs(rhos_first[:-1, ...]) + 1e-300
        violated = np.any(diffs > tol)
        return ~violated

    def _first_term(self):
        """(4/R^2) * integral_{RMIN}^{R} rho(r) r^2 dr, gridded uniformly in sqrt(r)
        (dense near r=0). No seam, no second grid shape -- see item 2 in the module
        docstring for why a seamed/near-R-dense grid was tried and rejected. Accuracy
        near R (including for narrow features parked at the evaluation point) comes
        from using enough points (DEFAULT_NUM_POINTS), not from a cleverer shape.
        """
        R = self.radii
        frac = np.linspace(0.0, 1.0, self.num_points)[:, None]
        sqrt_rmin = np.sqrt(MIN_INTEGRATION_RADIUS)
        xs = (sqrt_rmin + frac * (np.sqrt(R[None, :]) - sqrt_rmin)) ** 2   # shape (N, nR)

        if self.use_clipping:
            xs_arg = np.clip(xs, a_min=None, a_max=3.0)
        else:
            xs_arg = xs
        rhos = self.density_func(xs_arg, *self.params)
        rhos = np.atleast_1d(rhos)

        integrand = 4 * rhos * xs ** 2
        dxs = atleast_kd(np.gradient(xs, axis=0), integrand.ndim)
        first_term = trapz_(integrand, axis=0, dx=dxs) / R ** 2
        return first_term, rhos

    def _second_term(self):
        """2 * integral_R^inf rho(r) r / sqrt(r^2-R^2) dr, via r=R/cos(theta),
        gridded uniformly in sqrt(pi/2 - theta) (dense near theta=pi/2, i.e. r->inf)."""
        R = self.radii
        VMIN = 1e-10
        frac = np.linspace(0.0, 1.0, self.num_points)
        sqrt_vmin = np.sqrt(VMIN)
        v = (sqrt_vmin + frac * (np.sqrt(numpy.pi / 2) - sqrt_vmin)) ** 2
        thetas = np.sort(numpy.pi / 2 - v)                      # ascending, dense near pi/2
        thetas_ = atleast_kd(thetas[:, None], self.radii.ndim + 1)

        cos_thetas_abs = np.abs(np.cos(thetas_))
        density_arg = R[None, ...] / cos_thetas_abs
        if self.use_clipping:
            density_arg = np.clip(density_arg, a_min=None, a_max=3.0)
        rhos = self.density_func(density_arg, *self.params)
        rhos = np.atleast_1d(rhos)

        radii_b = atleast_kd(R[None, ...], rhos.ndim)
        thetas_b = atleast_kd(thetas_, rhos.ndim)
        integrand = 4 * radii_b * rhos / (4 * np.sin(thetas_b) + 3 - np.cos(2 * thetas_b))
        dthetas = atleast_kd(np.gradient(thetas, axis=0), integrand.ndim)
        second_term = trapz_(integrand, axis=0, dx=dthetas)
        return second_term, rhos

    def esd(self):
        pole_ok = self._pole_guard_ok()

        first_term, rhos_first = self._first_term()
        second_term, rhos_second = self._second_term()

        has_invalid = np.logical_or(self.check_density(rhos_first), self.check_density(rhos_second))
        invalid = np.logical_or(has_invalid, ~pole_ok)

        result = np.where(invalid, np.full_like(self.radii, np.inf), first_term - second_term)
        return result

    @classmethod
    def calculate(cls, radii, density_func, num_points=DEFAULT_NUM_POINTS, radial_axis_to_broadcast=None,
                  density_axis=None, params=(), use_cliping=False):
        return cls(
            radii=radii,
            density_func=density_func,
            num_points=num_points,
            radial_axis_to_broadcast=radial_axis_to_broadcast,
            density_axis=density_axis,
            params=params,
            use_clipping=use_cliping,
        ).esd()


def surface_density(radii, density_func, params=(), num_points=DEFAULT_NUM_POINTS, r_max=MAX_INTEGRATION_RADIUS):
    """Sigma(R) = 2 * integral_R^r_max rho(r) r / sqrt(r^2 - R^2) dr, for the reduced-shear model.

    With r = R cosh(u): Sigma(R) = 2R * integral rho(R cosh u) cosh(u) du over u in [0, arccosh(r_max/R)].
    The substitution removes the r = R singularity, and uniform u is uniform in log r at large r.
    Unlike Delta Sigma, Sigma needs rho to fall faster than 1/r, and for slow tails it depends on r_max
    (rho = r^-1.5 at R = 1: 4.84, 5.12, 5.20 for r_max = 1e2, 1e3, 1e4). Returns inf where the density
    is negative, infinite or NaN on the grid.
    """
    R = np.atleast_1d(radii)
    u = np.linspace(0.0, 1.0, num_points)[:, None] * np.arccosh(r_max / R)[None, :]
    rhos = np.atleast_1d(density_func(R[None, :] * np.cosh(u), *params))
    sigma = 2 * R * trapz_(rhos * np.cosh(u), axis=0, dx=np.gradient(u, axis=0))
    below = np.any(rhos < -1e-8)
    bad = np.logical_or(below, np.logical_or(np.any(np.isinf(rhos)), np.any(np.isnan(rhos))))
    return np.where(bad, np.full_like(R, np.inf), sigma)


# Drop-in alias matching the original class name, for minimal-diff swapping into
# WL_likelihood_CLASH.py / WL_likelihood.py (`from esd_fixed import ExcessSurfaceDensity`).
ExcessSurfaceDensity = ExcessSurfaceDensityFixed
