"""Per-cluster parameter codelength, replicating esr/fitting/match.py (without MPI /
the unique-eqs bookkeeping), so re-optimised params can be re-scored consistently.

match.py, per cluster:
  Sigma_j = 1/sqrt(F_jj), F = diag of the Hessian of negloglike at the best fit;
            if F_jj <= 0 / nan / inf: Sigma_j from the 68% interval of the 1D profile
            likelihood (get_sigma_from_integral)
  Delta_j = sqrt(12) * Sigma_j, then Delta_j = min(Delta_j, |p_j|) (inf -> |p_j|)
  codelen = k*log(2) + sum_j log(|p_j| / Delta_j)      (exact zeros excluded from k)
  snapping: subsets of params with |p|/Delta < 1 may be set to 0 (no refit) if
            negloglike + codelen improves.

best_description() is the original ESR snapping of match.py: only params with
Delta >= |p| may be set to 0, no refit, the other params keep their Delta at the fit.
"""
import itertools
import math

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

import esr_lite

LOG_1E3 = math.log(1e3)
_OFFSETS = 10.0 ** np.arange(-20, 10.5, 0.5)


class ClusterModel:
    """Jitted negloglike / batched negloglike / Hessian for one (function, cluster, N)."""

    def __init__(self, eq, k, lik, N):
        x, y, L = lik
        self.eq, self.k, self.lik, self.N = eq, k, lik, N
        nll = lambda q: esr_lite.nll_jax(eq, x, y, L, q, N)  # noqa: E731
        self._f = jax.jit(nll)
        self._vf = jax.jit(jax.vmap(nll))
        self._h = jax.jit(jax.hessian(nll))

    def nll(self, q):
        try:
            v = float(self._f(jnp.array(q, dtype=float)))
        except Exception:
            return np.inf
        return v if np.isfinite(v) else np.inf

    def nll_batch(self, Q):
        try:
            v = np.array(self._vf(jnp.array(Q, dtype=float)))
        except Exception:
            return np.full(len(Q), np.inf)
        return np.where(np.isfinite(v), v, np.inf)

    def fisher_diag(self, q):
        try:
            return np.array(jnp.diag(self._h(jnp.array(q, dtype=float))))
        except Exception:
            return np.full(self.k, np.nan)

    def profile_sigma(self, p, j):
        """68% half-width of the 1D likelihood profile in parameter j (match.py fallback)."""
        nll0 = self.nll(p)
        if not np.isfinite(nll0):
            return np.inf
        scale = abs(p[j]) if p[j] != 0 else 1.0
        bounds = []
        for sgn in (-1, 1):
            Q = np.tile(np.array(p, float), (len(_OFFSETS), 1))
            Q[:, j] = p[j] + sgn * scale * _OFFSETS
            v = self.nll_batch(Q)
            hit = np.where(~np.isfinite(v) | (v - nll0 > LOG_1E3))[0]
            if len(hit) == 0:
                return np.inf
            bounds.append(scale * _OFFSETS[hit[0]])
        b = max(bounds)
        grid = np.linspace(p[j] - b, p[j] + b, 1001)
        Q = np.tile(np.array(p, float), (len(grid), 1))
        Q[:, j] = grid
        v = self.nll_batch(Q)
        like = np.where(np.isfinite(v), np.exp(-(v - nll0)), 0.0)
        cum = np.concatenate([[0], np.cumsum(0.5 * (like[1:] + like[:-1]) * np.diff(grid))])
        if not cum[-1] > 0:
            return np.inf
        cdf = cum / cum[-1]
        lo = grid[np.searchsorted(cdf, 0.16)]
        hi = grid[min(np.searchsorted(cdf, 0.84), len(grid) - 1)]
        return 0.5 * (hi - lo) if hi > lo else np.inf

    def codelen(self, p, return_details=False):
        p = [float(v) for v in p[:self.k]]
        free = [j for j in range(self.k) if p[j] != 0]
        details = {}
        if not free:
            return (0.0, details) if return_details else 0.0
        Fd = self.fisher_diag(p)
        cl = len(free) * math.log(2.0)
        for j in free:
            sig = 1 / math.sqrt(Fd[j]) if (np.isfinite(Fd[j]) and Fd[j] > 0) else np.nan
            if not (np.isfinite(sig) and sig > 0):
                sig = self.profile_sigma(p, j)
            delta = math.sqrt(12.0) * sig if np.isfinite(sig) else abs(p[j])
            delta = min(delta, abs(p[j]))
            cl += math.log(abs(p[j]) / delta)
            details[j] = {'sigma': sig, 'delta': delta}
        return (cl, details) if return_details else cl


def cluster_codelen(eq, k, lik, p, N, return_details=False):
    return ClusterModel(eq, k, lik, N).codelen(p, return_details)


def _refit_with_zeros(model, p, zero_idx, maxiter=500):
    eq, k, (x, y, L), N = model.eq, model.k, model.lik, model.N
    keep = [j for j in range(k) if j not in zero_idx]
    keep_idx = jnp.array(keep)
    vg = jax.jit(jax.value_and_grad(
        lambda fr: esr_lite.nll_jax(eq, x, y, L, jnp.zeros(k).at[keep_idx].set(fr), N)))

    def fg(fr):
        try:
            v, g = vg(jnp.array(fr))
            v = float(v)
            g = np.nan_to_num(np.array(g), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            return 1e12, np.zeros(len(keep))
        return (v, g) if np.isfinite(v) else (1e12, np.zeros(len(keep)))

    try:
        res = minimize(fg, np.array([p[j] for j in keep], float), jac=True, method='BFGS',
                       options={'maxiter': maxiter, 'gtol': 1e-6})
        fr = list(res.x)
    except Exception:
        fr = [p[j] for j in keep]
    q = [0.0] * k
    for j, v in zip(keep, fr):
        q[j] = float(v)
    return q


def best_description(eq, k, lik, p, N, N_verify):
    """ESR snapping (original match.py), at the fit p:
      - Delta_j at p (codelen(): Fisher diagonal, profile-integral fallback, capped at |p_j|)
      - only params that cannot be encoded may be set to 0: Delta_j >= |p_j| (< 1 step)
      - every subset of those, NOT refit: the other params keep their fitted values and
        their Delta at p
      - keep the candidate with the lowest nll + codelen (p itself is a candidate)
    Only candidates valid at N_verify (validity-checked evaluator) count.
    Returns dict(total, nll, codelen, params, pinned, deltas)."""
    x, y, L = lik
    model = ClusterModel(eq, k, lik, N)
    p = [float(v) for v in p[:k]]
    _, det = model.codelen(p, return_details=True)
    unresolved = [j for j, d in det.items() if not d['delta'] < abs(p[j])]

    def total(q):
        if not np.isfinite(esr_lite.eval_nll(eq, x, y, L, q, N_verify)):
            return np.inf, np.inf, np.inf
        nll = esr_lite.eval_nll(eq, x, y, L, q, N)
        if not np.isfinite(nll):
            return np.inf, np.inf, np.inf
        cl = sum(math.log(2.0) + math.log(abs(p[j]) / det[j]['delta'])
                 for j in det if q[j] != 0)
        return nll + cl, nll, cl

    best_t, best_nll, best_cl = total(p)
    best = {'nll': best_nll, 'codelen': best_cl, 'params': p, 'pinned': []}
    for r in range(1, len(unresolved) + 1):
        for S in itertools.combinations(unresolved, r):
            q = [0.0 if j in S else p[j] for j in range(k)]
            t, nll, cl = total(q)
            if t < best_t - 1e-8:
                best_t = t
                best = {'nll': nll, 'codelen': cl, 'params': q, 'pinned': list(S)}
    best['total'] = best_t
    # the Delta charged for each param left non-zero (at the fit p); 0 if zero
    best['deltas'] = [float(det[j]['delta']) if (j in det and best['params'][j] != 0) else 0.0
                      for j in range(k)]
    return best
