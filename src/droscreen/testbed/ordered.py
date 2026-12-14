"""Ordered-cost test alone on the facility test bed (Proposition "ordered costs", Example "dominating" (a)).

The support points are in increasing order of the market level (the order of the KS band). The KS band
{P : |F_P(j) - F_hat(j)| <= r} contains the distribution p_bar with F_bar(j) = max(F_hat(j) - r, 0) for j < n
and F_bar(n) = 1, which moves the mass r from the lowest values of P_hat to the largest support point and
dominates every P in the band in the usual stochastic order. Steps on one instance:
  1. p_bar in closed form (no optimization);
  2. stochastic solve under p_bar: x_bar and RP(p_bar) (dual bound RP_lb used in the interval);
  3. scenario costs c = f(x_bar, s_j) and zeta(c) = half the largest decrease of c along the order;
     the interval RP_lb(p_bar) <= DDS <= DRP <= DEEV(x_bar) <= E_{p_bar} c + 2 zeta(c) needs only c
     (Proposition ordered-costs (ii)); its width also bounds VDRS(x_bar) and DVDI;
  4. for comparison, the exact DEEV(x_bar) (KS worst case of c, O(n log n)) gives the interval
     [RP_lb(p_bar), DEEV(x_bar)].
Times are wall clock including the model build. The nominal solve is not part of this test; its time is
taken from the main run of the same instance (results/testbed/main) in the analysis.
Usage:
  python -m droscreen.testbed.ordered <T1..T4> <medium|large> <path> <N> <h_rel> <out.csv> [M]
"""
import csv
import os
import sys
import time

import numpy as np

from droscreen.ks import dominating as dominating_ks
from droscreen.ks import worst_case as ks_support
from droscreen.ks import zeta
from droscreen.testbed import problems
from droscreen.testbed.pipeline import instance_and_sample, stochastic


def main(template, size, path, N, h_rel, out, support_size=None):
    inst, sample = instance_and_sample(template, size, int(path), int(N), float(h_rel), support_size)
    P_hat, r = sample.estimate, sample.radius
    t0 = time.perf_counter()
    p_bar = dominating_ks(P_hat, r)
    t_pbar = time.perf_counter() - t0
    RP_bar, RP_bar_lb, u_bar, t_sto = stochastic(inst, p_bar)
    t0 = time.perf_counter()
    c = problems.costs(inst, u_bar)
    E_bar, z = float(p_bar @ c), zeta(c)
    t_costs = time.perf_counter() - t0
    t0 = time.perf_counter()
    DEEV_bar, p_wc = ks_support(c, P_hat, r)
    t_deev = time.perf_counter() - t0
    row = dict(template=template, size=size, path=path, N=N, h_rel=h_rel, support_size=support_size,
               radius=r, RP_bar=RP_bar, RP_bar_lb=RP_bar_lb, E_bar=E_bar, zeta=z, DEEV_bar=DEEV_bar,
               upper_zeta=E_bar + 2 * z, tv_pbar_wc=0.5 * float(np.abs(p_wc - p_bar).sum()),
               t_pbar=t_pbar, t_sto=t_sto, t_costs=t_costs, t_deev=t_deev)
    new = not os.path.isfile(out)
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    print("ROW", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), int(a[3]), float(a[4]), a[5], int(a[6]) if len(a) > 6 else None)
