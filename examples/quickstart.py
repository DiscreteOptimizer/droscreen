"""Quickstart: the tests on a small capacity problem with a KS band, through the generic interface.

Capacity x in {0, 10, ..., 150} is bought at cost c per unit before the demand s in {20, 40, ..., 140} is
known; missing capacity costs q per unit and unused capacity h per unit:

    f(x, s) = c x + q (s - x)^+ + h (x - s)^+.

The ambiguity set is the KS band of radius r around the empirical law of N observations. The user supplies
two callbacks: a stochastic solve under a law p and the worst-case cost of a fixed decision. Here both are
exact (enumeration of the capacities, droscreen.ks.worst_case); in an application they are the user's
solver calls, and the stochastic solve returns a lower bound on its optimal value (e.g. the MIP dual bound).
The next law is the Kelley law over the band (droscreen.ks.restricted_master), as in the paper.

Run from the repository root:  uv run python examples/quickstart.py
"""
import numpy as np

import droscreen
from droscreen.ks import restricted_master, worst_case

support = np.arange(20, 141, 20, dtype=float)          # ordered demand values
capacities = np.arange(0, 151, 10, dtype=float)
c, q, h = 1.0, 3.0, 0.5
cost = (c * capacities[:, None] + q * np.maximum(support[None] - capacities[:, None], 0)
        + h * np.maximum(capacities[:, None] - support[None], 0))      # cost[x, s]

rng = np.random.default_rng(1)
true_law = np.array([0.05, 0.15, 0.3, 0.25, 0.15, 0.07, 0.03])
N = 30
p_hat = np.bincount(rng.choice(len(support), size=N, p=true_law), minlength=len(support)) / N
radius = np.sqrt(np.log(2 / 0.1) / (2 * N))           # DKW radius at level 90 percent


def stochastic(p):
    """Optimal capacity under p and its optimal value (here exact; in general a lower bound)."""
    x = int(np.argmin(cost @ p))
    return x, float(cost[x] @ p)


def deev(x):
    """Worst-case expected cost of capacity x over the KS band, and a worst-case law."""
    return worst_case(cost[x], p_hat, radius)


def kelley(res):
    """Next law: the maximizer of min_j E_p f(x_j, s) over the band, x_j = x_hat and all candidates."""
    return restricted_master(cost[[res.x_hat, *res.candidates]], p_hat, radius)[1]


x_hat, RP_hat = stochastic(p_hat)
result = droscreen.run_tests(x_hat, RP_hat, worst_case=deev, stochastic=stochastic, rounds=3, next_law=kelley)

print(f"nominal capacity {capacities[x_hat]:.0f}, RP(hat P) = {RP_hat:.2f}, DEEV(x_hat) = {result.DEEV_hat:.2f}")
for k, rd in enumerate(result.rounds, start=1):
    print(f"round {k}: candidate {capacities[result.candidates[k - 1]]:.0f}, "
          f"U = {rd.U:.3f}, L = {rd.L:.3f}, Gap = {rd.Gap:.3f}")
for rel in (0.01, 0.001):
    kind, k = result.decide(rel * abs(RP_hat))
    print(f"delta = {100 * rel:g} % of RP(hat P): {kind} (round {k}), best capacity {capacities[result.best]:.0f}")

# check against the exact robust problem (possible here because the capacities can be enumerated)
values = np.array([deev(x)[0] for x in range(len(capacities))])
DRP = values.min()
print(f"exact: DRP = {DRP:.2f} at capacity {capacities[values.argmin()]:.0f}, VDRS(x_hat) = {values[x_hat] - DRP:.3f}")
s = droscreen.split(result.DEEV_hat, RP_hat, DRP, result.DDS_lower)
print("decomposition of DEEV(x_hat) - RP(hat P) = {:.2f}: VDRS {:.2f}, DVDI <= {:.2f}, DDS - RP(hat P) >= {:.2f}"
      .format(s.total, s.VDRS, s.DVDI, s.DDS_minus_RP))
