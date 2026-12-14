"""Kolmogorov--Smirnov (KS) band on an ordered finite support.

The band of radius r around an empirical law p_hat on the ordered points
s_1 < ... < s_n is

    {p : p >= 0, sum p = 1, |F_p(j) - F_hat(j)| <= r for j = 1..n-1},

with F the cumulative distribution functions. All functions take the
probability vector ``estimate`` = p_hat in the order of the support.

* ``worst_case``: sup over the band of E_p c for a cost vector c, exactly, in
  O(n log n), with a maximizing law (the worst-case cost DEEV(x) of a fixed
  decision x when c holds its scenario costs);
* ``dominating``: the law p_bar of the band that is dominated by no other
  law of the band in the usual stochastic order (Example "dominating" (a) of
  the paper); for nondecreasing c, E_{p_bar} c is the worst case;
* ``zeta``: half the largest decrease of c along the order; for any c,
  E_{p_bar} c <= worst_case(c) <= E_{p_bar} c + 2 zeta(c)
  (Proposition "ordered costs" (ii) of the paper);
* ``restricted_master``: max over the band of min_j E_p c_j for the scenario costs c_j of the decisions
  found so far (an upper bound on DDS) and its maximizer, the next law of the Kelley rule of the tests.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.optimize import linprog


def _law(estimate):
    estimate = np.asarray(estimate, float)
    if (estimate.ndim != 1 or not len(estimate)
            or not np.all(np.isfinite(estimate))
            or np.any(estimate < 0)
            or not np.isclose(estimate.sum(), 1.0, atol=1e-10, rtol=0)):
        raise ValueError("estimate must be a probability vector")
    return estimate


def _radius(radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    return float(radius)


def worst_case(values, estimate, radius):
    """Exact sup of E_p values over the KS band and a maximizing law.

    Returns ``(value, law)``. Scenarios keep their order. A quantile at level
    t may occupy index j exactly when lower[j-1] < t <= upper[j]; selecting
    the largest cost in that moving index interval gives a nondecreasing
    quantile function and hence a feasible maximizing distribution.
    """
    estimate = _law(estimate)
    radius = _radius(radius)
    values = np.asarray(values, float)
    if values.shape != estimate.shape or not np.all(np.isfinite(values)):
        raise ValueError("values must be a finite vector matching estimate")
    # Rounding can push a cumulative sum one ulp above 1; clipping keeps
    # every entry level at or below the final exit level.
    cumulative = np.clip(np.cumsum(estimate)[:-1], 0.0, 1.0)
    entries = np.concatenate([[0.0], np.maximum(0.0, cumulative - radius)])
    exits = np.concatenate([np.minimum(1.0, cumulative + radius), [1.0]])
    boundaries = np.unique(np.concatenate([entries, exits]))
    masses = np.zeros(len(values))
    heap = []
    next_index = 0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        while next_index < len(values) and entries[next_index] <= left:
            heapq.heappush(heap, (-values[next_index], next_index))
            next_index += 1
        while heap and exits[heap[0][1]] <= left:
            heapq.heappop(heap)
        if not heap:
            raise ArithmeticError("empty feasible quantile interval")
        masses[heap[0][1]] += right - left
    return float(masses @ values), masses


def dominating(estimate, radius):
    """Closed-form law p_bar of the band with F_bar = max(F_hat - r, 0) below
    the largest point: the mass r moves from the lowest values of p_hat to
    the largest support point."""
    F = np.cumsum(np.asarray(estimate, float))
    F_bar = np.maximum(F - radius, 0.0)
    F_bar[-1] = 1.0
    p = np.maximum(np.diff(np.concatenate([[0.0], F_bar])), 0.0)
    return p / p.sum()


def zeta(values):
    """Half the largest decrease of ``values`` along the order, i.e. the
    sup-norm distance of ``values`` to the nondecreasing vectors."""
    c = np.asarray(values, float)
    return 0.5 * float(np.max(np.maximum.accumulate(c) - c))


def band_constraints(estimate, radius):
    """(A_ub, b_ub) with A_ub p <= b_ub describing |F_p(j) - F_hat(j)| <= radius, j = 1..n-1."""
    estimate = _law(estimate)
    n = len(estimate)
    L = np.tril(np.ones((n - 1, n)))
    G = np.cumsum(estimate)[:-1]
    return np.vstack([L, -L]), np.concatenate([G + radius, radius - G])


def restricted_master(costs, estimate, radius):
    """max over the band of min_j E_p costs[j] and a maximizer: ``(tau, p)``.

    ``costs`` holds one row of scenario costs per decision. tau >= DDS = sup_p RP(p) whenever the rows are
    scenario costs of feasible decisions; p is the next law of the Kelley rule."""
    C = np.atleast_2d(np.asarray(costs, float))
    J, n = C.shape
    A, b = band_constraints(estimate, _radius(radius))
    obj = np.zeros(n + 1); obj[-1] = -1.0                              # max tau
    A_ub = np.vstack([np.hstack([A, np.zeros((A.shape[0], 1))]),       # band
                      np.hstack([-C, np.ones((J, 1))])])               # tau <= E_p c_j
    b_ub = np.concatenate([b, np.zeros(J)])
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(f"restricted master LP failed: {res.message}")
    p = np.maximum(res.x[:n], 0.0)
    return -res.fun, p / p.sum()
