"""Screening tests of the paper (Proposition fast-screen) on the DRO model (K = 1) of Liu et al. (2022),
Section 6.1 instance (I = 10 sites, J = 20 customers, N = 36 demand samples).

  x_hat   SAA design on the 36 samples (hat P = their empirical law, which lies in the ambiguity set)
  DEEV(y) worst-case expected cost of a fixed design, bounds [LB, UB] from eval_fixed_y.deev
  p_k     worst-case discrete law of the newest candidate (rule alt)
  y_k     weighted SAA design at p_k, RP(p_k) from the MILP (MIPGap 1e-6, lower bound ObjBound)
  U_k     = DEEV^+(x_hat) - max_j RP^-(p_j)        >= VDRS(x_hat) + DVDI
  L_k     = max(0, DEEV^-(x_hat) - min_j DEEV^+(y_j)) <= VDRS(x_hat)
  Gap_k   = min_j DEEV^+(y_j) - max_j RP^-(p_j)     >= VDRS(y_best) + DVDI
Optional reference: DRP by enumerating all 2^I designs with eval_fixed_y.deev (exact for I = 10).

Usage: uv run python screen_sec61.py <authors' repository> <rounds> <out.csv> [enumerate: 0/1]
"""
import csv
import itertools
import os
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

import eval_fixed_y as E

F = E.F
I, J = E.I, E.J


def weighted_saa(points, weights, m, mipgap=1e-6):
    """min_y f'y + sum_n w_n Q(y, d_n): returns (UB, LB, y, time)."""
    N = points.shape[1]
    t0 = time.perf_counter()
    mod = gp.Model("wSAA")
    mod.Params.OutputFlag = 0
    mod.Params.MIPGap = mipgap
    y = mod.addVars(I, vtype=GRB.BINARY)
    x = mod.addVars(I, J, N, lb=0.0)
    for n in range(N):
        for j in range(J):
            mod.addConstr(x.sum("*", j, n) <= points[j, n])
        for i in range(I):
            mod.addConstr(x.sum(i, "*", n) <= m["q"][i] * y[i])
    obj = gp.quicksum(m["f"][i] * y[i] for i in range(I))
    obj += gp.quicksum(weights[n] * (float(m["r"] @ points[:, n])
                                     + gp.quicksum((m["c"][i, j] - m["r"][j]) * x[i, j, n]
                                                   for i in range(I) for j in range(J)))
                       for n in range(N))
    mod.setObjective(obj, GRB.MINIMIZE)
    mod.optimize()
    yv = np.array([round(y[i].X) for i in range(I)])
    return mod.ObjVal, mod.ObjBound, yv, time.perf_counter() - t0


def label(y):
    return "_".join(str(i + 1) for i in range(I) if y[i] > 0.5)


def main(repo, rounds, out, enumerate_all):
    m = E.load()
    S = F.read_xlsx(os.path.join(E.data, "Parameters_SAA.xlsx"))
    samples = S["demand"].T
    N = samples.shape[1]
    RP_hat, RP_hat_lb, y_hat, t_saa = weighted_saa(samples, np.full(N, 1.0 / N), m)
    lo_hat, hi_hat, pts, w, _, t_eval = E.deev(y_hat, m, verbose=False)
    row = dict(instance="sec6.1_K1", N=N, y_hat=label(y_hat), RP_hat=RP_hat, RP_hat_lb=RP_hat_lb,
               DEEV_hat_lo=lo_hat, DEEV_hat_hi=hi_hat, t_saa=t_saa, t_eval=t_eval)
    RP_lo, best_hi, best_y, t_cum = -np.inf, hi_hat, y_hat, 0.0
    for k in range(1, rounds + 1):
        ub, lb, yk, ts = weighted_saa(pts, w, m)
        lo_k, hi_k, pts, w, _, te = E.deev(yk, m, verbose=False)
        RP_lo = max(RP_lo, lb)
        if hi_k < best_hi:
            best_hi, best_y = hi_k, yk
        t_cum += ts + te
        row.update({f"y{k}": label(yk), f"U{k}": hi_hat - RP_lo, f"L{k}": max(0.0, lo_hat - best_hi),
                    f"Gap{k}": best_hi - RP_lo, f"t{k}": t_cum, f"npts{k}": len(w)})
        print(f"round {k}: y {label(yk)} RP(p) in [{lb:.1f}, {ub:.1f}] DEEV in [{lo_k:.1f}, {hi_k:.1f}] "
              f"U {row[f'U{k}']:.1f} L {row[f'L{k}']:.1f} Gap {row[f'Gap{k}']:.1f} t {t_cum:.1f}s", flush=True)
    if enumerate_all:
        t0 = time.perf_counter()
        vals = []
        for bits in itertools.product([0, 1], repeat=I):
            y = np.array(bits, dtype=float)
            lo, hi, _, _, _, _ = E.deev(y, m, verbose=False)
            vals.append((hi, lo, label(y)))
        vals.sort()
        row.update(DRP_hi=vals[0][0], DRP_lo=min(v[1] for v in vals), y_R=vals[0][2],
                   second_hi=vals[1][0], t_enum=time.perf_counter() - t0)
        print(f"enumeration: DRP in [{row['DRP_lo']:.2f}, {row['DRP_hi']:.2f}] y_R {row['y_R']} "
              f"time {row['t_enum']:.0f}s", flush=True)
    new = not os.path.isfile(out)
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    print("ROW", row)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "1")
