"""Sparse linear and mixed-integer models solved through the solver backend.

Variables are added in blocks (numpy index arrays of any shape) and
constraints as coordinate triplets, so that models with several hundred
thousand nonzeros are built without Python loops over single entries.
"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint

from .backend import AUDIT, get_backend

_LEGACY_STATUS = {"optimal": 0, "time_limit": 1, "infeasible": 2,
                  "unbounded": 3}


def is_infeasible(result) -> bool:
    """Whether a backend result reports an infeasible problem.

    The backend reports ``"error"`` when the solver cannot distinguish an
    infeasible from an unbounded problem; callers whose problem is bounded
    by construction read this as infeasibility.
    """
    if result.status == "infeasible":
        return True
    if result.status != "error":
        return False
    for entry in reversed(AUDIT.entries):
        if entry["call_id"] == result.call_id:
            return "nbounded" in str(entry.get("raw_status", ""))
    return False


def legacy_status(result) -> int:
    """Status code of a backend result: 0 optimal, 1 limit, 2 infeasible,
    3 unbounded, 4 anything else."""
    if is_infeasible(result):
        return 2
    return _LEGACY_STATUS.get(result.status, 4)


@dataclass
class Solution:
    """Result of a solve: values, objective, dual bound, status, seconds."""

    x: np.ndarray
    objective: float
    bound: float
    status: int
    seconds: float
    message: str

    @property
    def optimal(self) -> bool:
        return self.status == 0


class Model:
    """Minimisation model: blocks of variables and sparse constraint rows."""

    def __init__(self):
        self._lower, self._upper, self._cost, self._integer = [], [], [], []
        self._rows, self._cols, self._vals = [], [], []
        self._row_lower, self._row_upper = [], []
        self.variables = 0
        self.constraints = 0

    def add_variables(self, shape, lower=0.0, upper=np.inf, cost=0.0,
                      integer=False):
        """Block of variables; returns their indices with the given shape."""
        size = int(np.prod(shape))
        index = np.arange(self.variables, self.variables + size).reshape(shape)
        self.variables += size
        for store, value in ((self._lower, lower), (self._upper, upper),
                             (self._cost, cost)):
            store.append(np.broadcast_to(np.asarray(value, float),
                                         shape).ravel().copy())
        self._integer.append(np.full(size, 1 if integer else 0))
        return index

    def set_cost(self, index, cost):
        """Overwrite the objective coefficients of existing variables."""
        cost_vector = np.concatenate(self._cost)
        cost_vector[np.asarray(index).ravel()] = np.broadcast_to(
            np.asarray(cost, float), np.shape(index)).ravel()
        self._cost = [cost_vector]

    def add_constraints(self, count, rows, cols, vals, lower, upper):
        """``count`` rows: lower <= sum of vals * x[cols] <= upper.

        ``rows`` are local row numbers 0..count-1.
        """
        self._rows.append(np.asarray(rows).ravel() + self.constraints)
        self._cols.append(np.asarray(cols).ravel())
        self._vals.append(np.asarray(vals, float).ravel())
        self._row_lower.append(np.broadcast_to(
            np.asarray(lower, float), (count,)).copy())
        self._row_upper.append(np.broadcast_to(
            np.asarray(upper, float), (count,)).copy())
        self.constraints += count

    def matrix(self):
        return sp.csr_matrix(
            (np.concatenate(self._vals),
             (np.concatenate(self._rows), np.concatenate(self._cols))),
            shape=(self.constraints, self.variables))

    def solve(self, time_limit=600.0, gap=1e-4, backend=None) -> Solution:
        """Solve; mixed-integer if any variable is integer. ``backend`` names
        the solver backend (None: the process default)."""
        cost = np.concatenate(self._cost)
        start = time.perf_counter()
        result = get_backend(backend).solve_milp(
            cost, LinearConstraint(self.matrix(),
                                   np.concatenate(self._row_lower),
                                   np.concatenate(self._row_upper)),
            np.concatenate(self._integer),
            Bounds(np.concatenate(self._lower), np.concatenate(self._upper)),
            time_limit=time_limit, mip_gap=gap, tag="model.solve")
        seconds = time.perf_counter() - start
        status = legacy_status(result)
        if result.x is None:
            return Solution(None, np.nan, np.nan, status, seconds,
                            result.status)
        bound = result.bound
        if bound is None or not np.isfinite(bound):
            bound = result.value
        return Solution(result.x, float(result.value), float(bound),
                        status, seconds, result.status)
