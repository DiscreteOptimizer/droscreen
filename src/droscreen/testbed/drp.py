"""Distributionally robust problem (DRP) of the test bed on a finite support.

The DRP is the KS-dualised robust counterpart of ``problems.robust``:

    min  c(u) + b_ub' y + b_eq' v
    s.t. first-stage rows of u, recourse rows (w_j, e_j) of every scenario j,
         theta_j = sum (t - rho) w_j + pi sum e_j,
         A_ub' y + A_eq' v >= theta,  y >= 0,

where (A_ub, b_ub, A_eq, b_eq) describe the KS band of the sample. For fixed
capacities x its value is DEEV(x) = c(x) + sup_{p in KS} sum_j p_j Q(x, d_j).
``build_drp`` returns the arrays of this program; the pipeline
(``droscreen.testbed.pipeline``) solves it with gurobipy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint

from . import problems, sets
from .generators import empirical
from .instance import FacilityInstance
from .model import Model


@dataclass(frozen=True)
class KSSample:
    """Empirical law of N observations and the KS band of level beta."""

    estimate: np.ndarray
    size: int
    beta: float

    def __post_init__(self):
        if isinstance(self.size, bool) or int(self.size) != self.size \
                or self.size < 1:
            raise ValueError(f"sample size must be an integer >= 1, got "
                             f"{self.size!r}")
        if not 0.0 < self.beta < 1.0:
            raise ValueError(f"beta must lie in (0, 1), got {self.beta!r}")

    @property
    def radius(self) -> float:
        return math.sqrt(math.log(2 / self.beta) / (2 * self.size))

    def polytope(self) -> sets.Polytope:
        return sets.ks_band(self.estimate, self.size, self.beta)


def ks_sample(stream, sample_size: int, scenarios: int,
              beta: float) -> KSSample:
    """KS sample of the first ``sample_size`` entries of a scenario stream
    (``sample_size`` >= 1, ``beta`` in (0, 1), else ValueError)."""
    if isinstance(sample_size, bool) or int(sample_size) != sample_size \
            or sample_size < 1:
        raise ValueError(f"sample size must be an integer >= 1, got "
                         f"{sample_size!r}")
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must lie in (0, 1), got {beta!r}")
    return KSSample(empirical(np.asarray(stream), sample_size, scenarios),
                    int(sample_size), float(beta))


@dataclass
class DRPModel:
    """Arrays of the DRP and the variable blocks of its parts."""

    c: np.ndarray
    constraints: LinearConstraint
    integrality: np.ndarray
    bounds: Bounds
    layout: dict
    polytope: sets.Polytope
    lp: bool
    build_seconds: float
    sample: KSSample | None = None

    @property
    def variables(self) -> int:
        return self.c.size

    def violation(self, z) -> float:
        """Largest violation of rows, bounds and integrality at z, each
        relative to 1 + |right-hand side| as in the backend start check."""
        z = np.asarray(z, float)
        lower, upper = self.bounds.lb, self.bounds.ub
        activity = self.constraints.A @ z
        row_lower, row_upper = self.constraints.lb, self.constraints.ub
        with np.errstate(invalid="ignore"):
            parts = [
                (lower - z) / (1 + np.abs(lower)),
                (z - upper) / (1 + np.abs(upper)),
                (row_lower - activity) / (1 + np.abs(row_lower)),
                (activity - row_upper) / (1 + np.abs(row_upper)),
                np.abs(z - np.round(z))[self.integrality.astype(bool)]]
        worst = [np.where(np.isfinite(part), part, -np.inf).max(
            initial=-np.inf) for part in parts]
        return float(max(0.0, *worst))


def _first_stage_layout(instance: FacilityInstance, first: int) -> dict:
    """Variable blocks added by ``problems.first_stage`` from index first."""
    m = instance.sites
    position = first
    layout = {}

    def block(name, shape):
        nonlocal position
        size = int(np.prod(shape))
        layout[name] = np.arange(position, position + size).reshape(shape)
        position += size

    if instance.capacity == "modules":
        block("choice", (m, len(instance.levels)))
    elif instance.cost == "mixed":
        block("lam", (m, len(instance.mixed_breakpoints)))
        block("active", (m, len(instance.mixed_breakpoints) - 1))
    elif instance.cost != "linear":
        pieces = len(instance.breakpoints) - 1
        block("fill", (m, pieces))
        block("active", (m, pieces - 1))
    block("u", (m,))
    return layout


def build_drp(instance: FacilityInstance, sample: KSSample) -> DRPModel:
    """The DRP of ``problems.robust`` with the KS band of ``sample``."""
    start = time.perf_counter()
    polytope = sample.polytope()
    model = Model()
    layout = _first_stage_layout(instance, model.variables)
    stage = problems.first_stage(model, instance)
    if (not np.array_equal(stage["u"], layout["u"])
            or model.variables != layout["u"][-1] + 1):
        raise RuntimeError("first-stage layout does not match the model")
    scenarios = np.arange(instance.scenarios)
    w, e = problems.recourse(model, instance, scenarios, stage["u"])
    model.set_cost(np.concatenate([w.ravel(), e.ravel()]), 0.0)
    theta = problems._scenario_costs(model, instance, w, e)
    first_dual = model.variables
    polytope.add_dual(model, theta)
    rows_ub, rows_eq = polytope.a_ub.shape[0], polytope.a_eq.shape[0]
    layout.update(
        w=w, e=e, theta=theta,
        dual_ub=np.arange(first_dual, first_dual + rows_ub),
        dual_eq=np.arange(first_dual + rows_ub,
                          first_dual + rows_ub + rows_eq))
    if model.variables != first_dual + rows_ub + rows_eq:
        raise RuntimeError("dual layout does not match the model")
    # Model keeps its blocks as lists; they are concatenated as in
    # Model.solve.
    integrality = np.concatenate(model._integer)
    return DRPModel(
        c=np.concatenate(model._cost),
        constraints=LinearConstraint(model.matrix(),
                                     np.concatenate(model._row_lower),
                                     np.concatenate(model._row_upper)),
        integrality=integrality,
        bounds=Bounds(np.concatenate(model._lower),
                      np.concatenate(model._upper)),
        layout=layout, polytope=polytope, lp=not integrality.any(),
        build_seconds=time.perf_counter() - start, sample=sample)

