"""Ambiguity sets on the finite scenario support.

Every set is a polytope in the variables x = (p, z) >= 0, where p is the
distribution on the n scenarios and z are auxiliary variables (the
transport plan of the Wasserstein ball), described by
A_ub x <= b_ub and A_eq x = b_eq.  From this description the module builds

* support and infimum values of a linear function of p (one LP each);
* the primal block of the joint programs (``add_primal``);
* the dual block of the robust program (``add_dual``): by LP duality,
  sup { theta' p : x in set } = min { b_ub' y + b_eq' w :
  A_ub' y + A_eq' w >= (theta, 0), y >= 0 }, so theta may be a vector of
  model variables.
"""

import math

import numpy as np
import scipy.sparse as sp

from .backend import get_backend


class Polytope:
    """Set of distributions p with auxiliary variables z."""

    def __init__(self, n, extra, a_ub, b_ub, a_eq, b_eq, name):
        self.n, self.extra = n, extra
        self.a_ub, self.b_ub = sp.csr_matrix(a_ub), np.asarray(b_ub, float)
        self.a_eq, self.b_eq = sp.csr_matrix(a_eq), np.asarray(b_eq, float)
        self.name = name

    @property
    def size(self):
        return self.n + self.extra

    def _linprog(self, objective):
        result = get_backend().solve_lp(
            objective, A_ub=self.a_ub, b_ub=self.b_ub, A_eq=self.a_eq,
            b_eq=self.b_eq, bounds=(0, None), tag="sets.polytope")
        if result.status != "optimal":
            raise RuntimeError(f"{self.name}: solver status {result.status}")
        return result

    def support(self, theta):
        """max over the set of theta' p; returns value and maximiser p."""
        objective = np.concatenate([-np.asarray(theta, float),
                                    np.zeros(self.extra)])
        result = self._linprog(objective)
        return -float(result.value), result.x[:self.n]

    def infimum(self, theta):
        """min over the set of theta' p; returns value and minimiser p."""
        objective = np.concatenate([np.asarray(theta, float),
                                    np.zeros(self.extra)])
        result = self._linprog(objective)
        return float(result.value), result.x[:self.n]

    def largest_masses(self):
        """max over the set of p_j for every j (bounds for McCormick)."""
        return np.array([self.support(np.eye(self.n)[j])[0]
                         for j in range(self.n)])

    def add_primal(self, model):
        """Variables (p, z) and the rows of the set; returns indices of p."""
        x = model.add_variables(self.size, 0.0, np.inf)
        for matrix, rhs, lower in ((self.a_ub, self.b_ub, -np.inf),
                                   (self.a_eq, self.b_eq, None)):
            if matrix.shape[0] == 0:
                continue
            coo = matrix.tocoo()
            model.add_constraints(matrix.shape[0], coo.row, x[coo.col],
                                  coo.data, rhs if lower is None else lower,
                                  rhs)
        return x[:self.n]

    def add_dual(self, model, theta):
        """Dual of sup theta' p for model variables theta (length n).

        Adds the dual variables with their objective coefficients and the
        rows A_ub' y + A_eq' w - (theta, 0) >= 0.
        """
        y = model.add_variables(self.a_ub.shape[0], 0.0, np.inf, self.b_ub)
        w = model.add_variables(self.a_eq.shape[0], -np.inf, np.inf,
                                self.b_eq)
        rows, cols, vals = [], [], []
        for matrix, dual in ((self.a_ub, y), (self.a_eq, w)):
            coo = matrix.T.tocoo()
            rows.append(coo.row)
            cols.append(dual[coo.col])
            vals.append(coo.data)
        rows.append(np.arange(self.n))
        cols.append(np.asarray(theta))
        vals.append(-np.ones(self.n))
        model.add_constraints(self.size, np.concatenate(rows),
                              np.concatenate(cols), np.concatenate(vals),
                              0.0, np.inf)

    def master(self, rows):
        """max_p min_c rows[c]' p over the set (PDDS on given columns).

        Returns the value, the maximiser p and the dual weights of the
        columns, which form the randomised decision of the restricted
        problem.
        """
        rows = np.atleast_2d(np.asarray(rows, float))
        count = rows.shape[0]
        # Variables (p, z, t); maximise t subject to t <= rows[c]' p.
        objective = np.zeros(self.size + 1)
        objective[-1] = -1.0
        column_rows = sp.hstack([sp.csr_matrix(-rows),
                                 sp.csr_matrix((count, self.extra)),
                                 sp.csr_matrix(np.ones((count, 1)))])
        a_ub = sp.vstack([column_rows,
                          sp.hstack([self.a_ub,
                                     sp.csr_matrix((self.a_ub.shape[0], 1))])])
        b_ub = np.concatenate([np.zeros(count), self.b_ub])
        a_eq = sp.hstack([self.a_eq, sp.csr_matrix((self.a_eq.shape[0], 1))])
        bounds = [(0, None)] * self.size + [(None, None)]
        result = get_backend().solve_lp(
            objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=self.b_eq,
            bounds=bounds, tag="sets.master")
        if result.status != "optimal":
            raise RuntimeError(f"{self.name} master: solver status "
                               f"{result.status}")
        weights = -result.duals[:count]
        return -float(result.value), result.x[:self.n], weights


def ks_band(estimate, sample_size, beta):
    """Kolmogorov-Smirnov band of DKW half-width around the empirical law.

    The scenarios are ordered by total demand; the band bounds the
    cumulative sums C_j(p) = p_1 + ... + p_j for j < n.
    """
    n = len(estimate)
    radius = math.sqrt(math.log(2 / beta) / (2 * sample_size))
    cumulative = np.cumsum(estimate)[:-1]
    lower = np.maximum(cumulative - radius, 0.0)
    upper = np.minimum(cumulative + radius, 1.0)
    triangle = sp.csr_matrix(np.tril(np.ones((n - 1, n))))
    a_ub = sp.vstack([triangle, -triangle])
    b_ub = np.concatenate([upper, -lower])
    a_eq = sp.csr_matrix(np.ones((1, n)))
    polytope = Polytope(n, 0, a_ub, b_ub, a_eq, [1.0], "KS")
    polytope.radius = radius
    return polytope


def wasserstein_ball(estimate, distance, radius):
    """Type-1 Wasserstein ball of the given radius on the finite support.

    Transport plan z[l, k] from every observed scenario l to every
    scenario k: sum_k z[l, k] = estimate_l, sum_l z[l, k] = p_k and
    sum distance[l, k] z[l, k] <= radius.
    """
    n = len(estimate)
    observed = np.flatnonzero(estimate > 0)
    count = len(observed)
    extra = count * n
    plan = np.arange(extra).reshape(count, n) + n
    rows_out = np.repeat(np.arange(count), n)
    out_flow = sp.csr_matrix((np.ones(extra), (rows_out, plan.ravel())),
                             shape=(count, n + extra))
    in_rows = np.tile(np.arange(n), count)
    in_flow = sp.csr_matrix(
        (np.concatenate([np.ones(extra), -np.ones(n)]),
         (np.concatenate([in_rows, np.arange(n)]),
          np.concatenate([plan.ravel(), np.arange(n)]))),
        shape=(n, n + extra))
    cost_row = sp.csr_matrix(
        (distance[observed].ravel(), (np.zeros(extra, int), plan.ravel())),
        shape=(1, n + extra))
    polytope = Polytope(n, extra, cost_row, [radius],
                        sp.vstack([out_flow, in_flow]),
                        np.concatenate([estimate[observed], np.zeros(n)]),
                        "W")
    polytope.radius = radius
    return polytope


def contains(polytope, p, tolerance=1e-9):
    """Whether the distribution p lies in the set."""
    p = np.asarray(p, float)
    if polytope.extra == 0:
        x = p
        return bool(np.all(polytope.a_ub @ x <= polytope.b_ub + tolerance)
                    and np.allclose(polytope.a_eq @ x, polytope.b_eq,
                                    atol=tolerance))
    # Wasserstein: fix p and check feasibility of the transport plan.
    a_eq = polytope.a_eq[:, polytope.n:]
    b_eq = polytope.b_eq - polytope.a_eq[:, :polytope.n] @ p
    a_ub = polytope.a_ub[:, polytope.n:]
    result = get_backend().solve_lp(
        np.asarray(a_ub.todense()).ravel(), A_eq=a_eq, b_eq=b_eq,
        bounds=(0, None), tag="sets.contains")
    return bool(result.status == "optimal"
                and result.value <= polytope.b_ub[0] + tolerance)
