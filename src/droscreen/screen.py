"""Tests of the paper for a distributionally robust problem (DRP), independent of the application.

Notation (paper, Sections 3 and 4): f(x, s) the cost of decision x in scenario s, P the ambiguity set,
hat P the nominal law,

    RP(p)    = min_x E_p f(x, s)              stochastic optimal value under p,
    DEEV(x)  = sup_{p in P} E_p f(x, s)       worst-case cost of a fixed decision,
    DRP      = min_x DEEV(x),                 DDS = sup_{p in P} RP(p) <= DRP,
    VDRS(x)  = DEEV(x) - DRP,                 DVDI = DRP - DDS.

The tests use only stochastic solves and worst-case evaluations of fixed decisions. After round k, with
LB_k = max_j RP^-(p_j) <= DDS (dual bounds of the stochastic solves) and the candidates x_1, ..., x_k,
Proposition "fast screen" gives

    U_k   = DEEV(x_0) - LB_k                >= VDRS(x_0) + DVDI     (x_0 the nominal decision)
    L_k   = DEEV(x_0) - min_j DEEV(x_j)     <= VDRS(x_0)
    Gap_k = min_j DEEV(x_j) - LB_k          >= VDRS(x_best) + DVDI

and the decision at a tolerance delta: retain x_0 if U_k <= delta, replace the robust solve by the best
candidate if Gap_k <= delta, improve if L > delta after the last round, otherwise open.

``run_tests`` drives the rounds through two user callbacks; ``decide`` applies the rule to recorded
bounds; ``split`` gives the decomposition DEEV(x_0) - RP(hat P) = VDRS(x_0) + DVDI + (DDS - RP(hat P))
(Corollary "vdrs-zero") from the values a run produces.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RETAIN, REPLACE, IMPROVE, OPEN = "retain", "replace", "improve", "open"


@dataclass(frozen=True)
class Round:
    """Bounds of Proposition "fast screen" after one round (absolute values, in cost units)."""

    U: float
    L: float
    Gap: float


@dataclass
class TestResult:
    """Record of a run of ``run_tests``."""

    RP_hat: float                     # RP(hat P), value of the nominal stochastic solve
    DEEV_hat: float                   # DEEV(x_0)
    rounds: list[Round] = field(default_factory=list)
    candidates: list[Any] = field(default_factory=list)   # x_1, x_2, ... in the order of the rounds
    DEEV: list[float] = field(default_factory=list)       # DEEV(x_k)
    RP_lower: list[float] = field(default_factory=list)   # RP^-(p_k)
    laws: list[np.ndarray] = field(default_factory=list)  # p_1, p_2, ...
    x_hat: Any = None

    @property
    def best(self):
        """The candidate with the smallest worst-case cost (x_0 if no candidate is better)."""
        if not self.DEEV or min(self.DEEV) >= self.DEEV_hat:
            return self.x_hat
        return self.candidates[int(np.argmin(self.DEEV))]

    @property
    def DDS_lower(self) -> float:
        """max(RP(hat P), max_k RP^-(p_k)), a lower bound on DDS (and on DRP)."""
        return max([self.RP_hat, *self.RP_lower])

    def decide(self, delta: float, last_round_is_final: bool = True):
        return decide(self.rounds, delta, last_round_is_final)


def bounds(DEEV_hat: float, RP_lower: Sequence[float], DEEV_candidates: Sequence[float]) -> Round:
    """U, L and Gap of Proposition "fast screen" from all values so far."""
    LB = max(RP_lower) if len(RP_lower) else -math.inf
    best = min([DEEV_hat, *DEEV_candidates])
    return Round(U=DEEV_hat - LB, L=DEEV_hat - best, Gap=best - LB)


def decide(rounds: Sequence[Round], delta: float, last_round_is_final: bool = True) -> tuple[str, int]:
    """Decision of the tests at tolerance ``delta`` (absolute) and the round (1-based) at which it is made.

    The rounds are read in order; the first round with U <= delta retains x_0, the first with
    Gap <= delta replaces the robust solve by the best candidate. If no round decides, the result is
    improve if L > delta after the last round (x_0 must change; the robust solve is still needed) and
    open otherwise. With ``last_round_is_final=False`` an undecided state is reported as open.
    """
    for k, r in enumerate(rounds, start=1):
        if r.U <= delta:
            return RETAIN, k
        if r.Gap <= delta:
            return REPLACE, k
    if not rounds:
        return OPEN, 0
    if last_round_is_final and rounds[-1].L > delta:
        return IMPROVE, len(rounds)
    return OPEN, len(rounds)


def run_tests(
    x_hat: Any,
    RP_hat: float,
    worst_case: Callable[[Any], tuple[float, np.ndarray]],
    stochastic: Callable[[np.ndarray], tuple[Any, float]],
    rounds: int = 3,
    next_law: Callable[[TestResult], np.ndarray] | None = None,
    delta: float | None = None,
) -> TestResult:
    """Run the tests for a nominal decision ``x_hat`` with nominal value ``RP_hat``.

    worst_case(x)  -> (DEEV(x), a worst-case law of x)                     (exact or an upper bound)
    stochastic(p)  -> (x_p, lower bound on RP(p)), x_p a (near) optimal decision under p
    next_law(res)  -> the next law p_{k+1}; default: a worst-case law of the newest candidate.
                     For polyhedral sets the paper uses the Kelley law, the maximizer of
                     min_j E_p f(x_j, s) over the set (restricted master problem).
    delta          -> if given, stop as soon as the tests decide (retain or replace).

    Laws are arrays over a common finite support. The decision is ``result.decide(delta)``.
    """
    DEEV_hat, p = worst_case(x_hat)
    res = TestResult(RP_hat=float(RP_hat), DEEV_hat=float(DEEV_hat), x_hat=x_hat)
    for _ in range(rounds):
        res.laws.append(np.asarray(p, float))
        x_k, lb = stochastic(p)
        deev_k, p_k = worst_case(x_k)
        res.candidates.append(x_k)
        res.RP_lower.append(float(lb))
        res.DEEV.append(float(deev_k))
        res.rounds.append(bounds(res.DEEV_hat, res.RP_lower, res.DEEV))
        if delta is not None and decide(res.rounds, delta, last_round_is_final=False)[0] in (RETAIN, REPLACE):
            break
        p = next_law(res) if next_law is not None else p_k
    return res


@dataclass(frozen=True)
class Split:
    """Decomposition of DEEV(x_0) - RP(hat P) into three parts that add up exactly.

    VDRS = DEEV(x_0) - DRP^+                (VDRS(x_0) up to the tolerance of the robust solve)
    DVDI = DRP^+ - DDS^-                    (an upper bound on DVDI)
    DDS_minus_RP = DDS^- - RP(hat P)        (a lower bound on DDS - RP(hat P))

    with DRP^+ an upper bound on DRP and DDS^- a lower bound on DDS; ``split`` raises DDS^- to RP(hat P) if it
    is lower, since RP(hat P) <= DDS. Any looseness of DDS^- moves weight from the last part to the middle one.
    """

    total: float
    VDRS: float
    DVDI: float
    DDS_minus_RP: float

    def shares(self) -> tuple[float, float, float]:
        """The three parts in percent of the total."""
        if self.total <= 0:
            return (0.0, 0.0, 0.0)
        return tuple(100.0 * v / self.total for v in (self.VDRS, self.DVDI, self.DDS_minus_RP))


def split(DEEV_hat: float, RP_hat: float, DRP_upper: float, DDS_lower: float) -> Split:
    """Decomposition of Corollary "vdrs-zero" from DEEV(x_0), RP(hat P), DRP^+ and DDS^-."""
    DDS_lower = min(max(DDS_lower, RP_hat), DRP_upper)
    return Split(total=DEEV_hat - RP_hat, VDRS=DEEV_hat - DRP_upper, DVDI=DRP_upper - DDS_lower,
                 DDS_minus_RP=DDS_lower - RP_hat)
