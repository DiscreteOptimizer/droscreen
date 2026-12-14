"""Tests of the paper on the facility test bed (Section "Computational Study").

One run takes one instance (class T1..T4, network size, path, sample size N, holding cost h) and writes
one CSV row. Steps, as in the paper:

  round 0  (--round0, used without holding cost) ordered-cost round under the closed-form dominating law
           p_bar of the KS band (droscreen.ks.dominating), before the nominal solve. Gap0 = DEEV(x_bar) -
           RP^-(p_bar); if Gap0 <= delta, x_bar replaces the robust solve. Otherwise it replaces round 1:
           x_bar and p_bar enter the bounds, "round 1" is the state right after the evaluation of x_hat
           (t1 = 0), and rounds 2 and 3 use the Kelley law over all candidates.
  x_hat    stochastic solve at the empirical law hat P (relative MIP gap 1e-4, as the robust solve)
  DEEV(x)  exact KS worst case of a fixed capacity (droscreen.ks.worst_case on its scenario costs)
  p_k      p_1 worst law of x_hat, p_{k+1} maximizes min_j p'Q_j over the KS band (an LP; Q_j scenario costs
           of all candidates so far)
  x_k      stochastic solve at p_k; RP(p_k) >= its dual bound
  U_k, L_k, Gap_k  bounds of Proposition "fast screen" after round k
  robust   reference solve of the DRP (droscreen.testbed.drp.build_drp) with gurobipy, one thread, 3600 s;
           the time at which incumbent - bound <= delta |RP(hat P)| (delta 1 and 0.1 percent) is read from a
           MIP callback. All times are wall clock including the model build.
  DDS      post-analysis (--dds-iters > 0): restricted master max_p min_{x in J} p'Q_x over the KS band,
           J all candidates and the robust decision, plus stochastic solves at its maximizers; it gives
           DDS in [DDS_lo, DDS_hi] and DVDI in [DRP_lb - DDS_hi, DRP_ub - DDS_lo].

The holding cost h (per unit of unused capacity) is h_rel times the mean unit capacity cost of the
instance. The KS band lies on all M support points of the true law (M = 250 in the paper).

Usage:
  python -m droscreen.testbed.pipeline <T1..T4> <medium|large> <path> <N> <h_rel> <out.csv>
      [--support-size M] [--rounds 3] [--dds-iters 20] [--round0]
"""
import argparse
import csv
import dataclasses
import os
import time

import numpy as np
from scipy.optimize import linprog

from droscreen.ks import dominating as dominating_ks
from droscreen.ks import worst_case as ks_support
from droscreen.ks import zeta
from droscreen.testbed import drp, generators, problems

LIMIT = 3600.0
GAP = 1e-4                  # relative MIP gap of the stochastic solves, as in the robust solve
BETA = 0.1                  # KS band of level 1 - BETA (DKW radius)
SIZES = {"medium": {"T1": (46, 91, 100), "T2": (30, 61, 100), "T3": (14, 27, 100), "T4": (20, 41, 100)},
         "large": {"T1": (104, 205, 100), "T2": (101, 206, 100), "T3": (47, 91, 100), "T4": (68, 138, 100)}}


def instance_and_sample(template, size, path, N, h_rel, support_size=None):
    """Instance and KS sample. support_size M replaces the number of scenarios of SIZES (the true law lives
    on M points); the KS band lies on all M points."""
    dims = SIZES[size][template]
    if support_size is not None:
        dims = (dims[0], dims[1], int(support_size))
    inst = generators.finite_instance(template, dims, size, path)
    inst = dataclasses.replace(inst, holding=float(h_rel * inst.unit_cost.mean()))
    stream = generators.finite_stream(inst, "s1f", template, size, path, 5000)
    sample = drp.ks_sample(stream, N, inst.scenarios, BETA)
    return inst, sample


def stochastic(inst, law):
    t0 = time.perf_counter()
    sol, u = problems.stochastic(inst, law, time_limit=LIMIT, gap=GAP)
    if sol.x is None:
        raise RuntimeError(f"stochastic solve failed: {sol.message}")
    return sol.objective, sol.bound, np.asarray(u, float), time.perf_counter() - t0


def kelley_ks(Qs, poly):
    """max_p min_j p'Q_j over the KS band: (tau, p)."""
    n = len(Qs[0]); J = len(Qs)
    c = np.zeros(n + 1); c[-1] = -1.0                       # max tau
    A_ub = [np.hstack([poly.a_ub.toarray(), np.zeros((poly.a_ub.shape[0], 1))])]
    b_ub = [poly.b_ub]
    for Q in Qs:                                            # tau - p'Q_j <= 0
        A_ub.append(np.hstack([-np.asarray(Q)[None], [[1.0]]])); b_ub.append([0.0])
    A_eq = np.hstack([poly.a_eq.toarray(), np.zeros((1, 1))])
    res = linprog(c, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=poly.b_eq,
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if res.status != 0:
        raise RuntimeError("Kelley LP failed")
    p = np.maximum(res.x[:n], 0); p /= p.sum()
    return -res.fun, p


def dro(inst, sample, absgaps):
    """Reference DRO solve with gurobipy; returns (ub, lb, u, time, status, times to the absolute gaps)."""
    import gurobipy as gp                    # imported here so that the rest of the module runs without Gurobi
    from gurobipy import GRB
    t0 = time.perf_counter()                 # wall clock from the model build on, as for the stochastic solves
    model = drp.build_drp(inst, sample)
    g = gp.Model("drp"); g.Params.OutputFlag = 0; g.Params.Threads = 1; g.Params.TimeLimit = LIMIT
    g.Params.MIPGap = 1e-4
    lb, ub = model.bounds.lb, model.bounds.ub
    vt = np.where(model.integrality.astype(bool), GRB.INTEGER, GRB.CONTINUOUS)
    x = g.addMVar(model.variables, lb=lb, ub=ub, vtype=vt, obj=model.c)
    A = model.constraints.A.tocsr(); rl, ru = model.constraints.lb, model.constraints.ub
    eq = np.isclose(rl, ru); le = ~eq & np.isfinite(ru); ge = ~eq & np.isfinite(rl)
    if eq.any(): g.addConstr(A[eq] @ x == ru[eq])
    if le.any(): g.addConstr(A[le] @ x <= ru[le])
    if ge.any(): g.addConstr(A[ge] @ x >= rl[ge])
    hit = [np.inf] * len(absgaps)
    setup = [0.0]                            # build time before optimize, added to the Gurobi runtime

    def cb(m, where):
        if where == GRB.Callback.MIP:
            inc, bnd = m.cbGet(GRB.Callback.MIP_OBJBST), m.cbGet(GRB.Callback.MIP_OBJBND)
            t = m.cbGet(GRB.Callback.RUNTIME)
            for k, a in enumerate(absgaps):
                if np.isinf(hit[k]) and inc < GRB.INFINITY and inc - bnd <= a:
                    hit[k] = setup[0] + t
    setup[0] = time.perf_counter() - t0
    g.optimize(cb)
    total = time.perf_counter() - t0
    if g.SolCount == 0:
        raise RuntimeError("DRO solve found no solution")
    upper = g.ObjVal
    lower = g.ObjBound if model.integrality.any() else g.ObjVal
    for k, a in enumerate(absgaps):                          # LP, or a gap reached only at the end
        if np.isinf(hit[k]) and upper - lower <= a:
            hit[k] = total
    u = x.X[model.layout["u"]]
    return upper, lower, u, total, "optimal" if g.Status == GRB.OPTIMAL else f"status{g.Status}", hit


def main(template, size, path, N, h_rel, out, support_size=None, rounds=3, dds_iters=20, round0=False):
    inst, sample = instance_and_sample(template, size, int(path), int(N), float(h_rel), support_size)
    poly, P_hat, r = sample.polytope(), sample.estimate, sample.radius
    r0 = {}
    if round0:      # ordered-cost round 0: stochastic solve under p_bar, x_bar and p_bar become candidates
        t0 = time.perf_counter()
        p_bar = dominating_ks(P_hat, r)
        _, RP_bar_lb, u_bar, _ = stochastic(inst, p_bar)
        Q_bar = problems.costs(inst, u_bar)
        DEEV_bar, _ = ks_support(Q_bar, P_hat, r)
        z = zeta(Q_bar)
        r0 = dict(round0=1, RP_bar_lb=RP_bar_lb, E_bar=float(p_bar @ Q_bar), zeta=z, DEEV_bar=DEEV_bar,
                  upper_zeta=float(p_bar @ Q_bar) + 2 * z, Gap0=DEEV_bar - RP_bar_lb,
                  t_r0=time.perf_counter() - t0)
    RP_hat, RP_hat_lb, u_hat, t_saa = stochastic(inst, P_hat)
    t0 = time.perf_counter()
    Q_hat = problems.costs(inst, u_hat)
    DEEV_hat, p = ks_support(Q_hat, P_hat, r)
    t_eval = time.perf_counter() - t0
    row = dict(template=template, size=size, path=path, N=N, h_rel=h_rel, holding=inst.holding,
               sites=inst.sites, customers=inst.customers, support_size=support_size or SIZES[size][template][2],
               support="full", scenarios=inst.scenarios, RP_hat=RP_hat, RP_hat_lb=RP_hat_lb,
               DEEV_hat=DEEV_hat, t_saa=t_saa, t_eval=t_eval, **r0)
    Qs, LB, best, t_cum = [Q_hat], -np.inf, DEEV_hat, 0.0
    first = 1
    if r0:          # round 0 replaces round 1: the state after the nominal solve is recorded as round 1
        Qs.append(Q_bar)
        LB, best = RP_bar_lb, min(best, DEEV_bar)
        _, p = kelley_ks(Qs, poly)
        row.update(U1=DEEV_hat - LB, L1=DEEV_hat - best, Gap1=best - LB, t1=0.0)
        first = 2
    for k in range(first, rounds + 1):
        _, lb, u_k, ts = stochastic(inst, p)
        t1 = time.perf_counter()
        Q_k = problems.costs(inst, u_k)
        DEEV_k, _ = ks_support(Q_k, P_hat, r)
        Qs.append(Q_k)
        _, p = kelley_ks(Qs, poly)
        LB, best = max(LB, lb), min(best, DEEV_k)
        t_cum += ts + time.perf_counter() - t1
        row.update({f"U{k}": DEEV_hat - LB, f"L{k}": DEEV_hat - best, f"Gap{k}": best - LB, f"t{k}": t_cum})
    ub, lbR, u_R, t_dro, status, (t1p, t01p) = dro(inst, sample, [0.01 * abs(RP_hat), 0.001 * abs(RP_hat)])
    Q_R = problems.costs(inst, u_R)
    DEEV_xR, _ = ks_support(Q_R, P_hat, r)
    row.update(DRP_ub=min(ub, DEEV_xR), DRP_lb=lbR, DEEV_xR=DEEV_xR, dro_status=status, t_dro=t_dro,
               t_dro_gap1=t1p, t_dro_gap01=t01p,
               VDRS_hat_lo=DEEV_hat - min(ub, DEEV_xR), VDRS_hat_hi=DEEV_hat - lbR)
    if dds_iters > 0:
        t0 = time.perf_counter()
        Qs.append(Q_R)
        dds_lo, dds_hi = LB, np.inf
        for it in range(dds_iters + 1):
            tau, pm = kelley_ks(Qs, poly)
            dds_hi = min(dds_hi, tau)
            if dds_hi - dds_lo <= 1e-5 * abs(RP_hat) or it == dds_iters:
                break
            _, lb, u_m, _ = stochastic(inst, pm)
            dds_lo = max(dds_lo, lb)
            Qs.append(problems.costs(inst, u_m))
        row.update(DDS_lo=dds_lo, DDS_hi=dds_hi, DVDI_lo=lbR - dds_hi, DVDI_hi=row["DRP_ub"] - dds_lo,
                   n_dds=it, t_dds=time.perf_counter() - t0)
    new = not os.path.isfile(out)
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    print("ROW", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def cli(argv=None):
    ap = argparse.ArgumentParser(description="Tests and reference robust solve on one test bed instance.")
    ap.add_argument("template", choices=sorted(SIZES["medium"]))
    ap.add_argument("size", choices=sorted(SIZES))
    ap.add_argument("path", type=int)
    ap.add_argument("N", type=int, help="sample size")
    ap.add_argument("h_rel", type=float, help="holding cost relative to the mean unit capacity cost")
    ap.add_argument("out", help="CSV file; the row is appended")
    ap.add_argument("--support-size", type=int, default=None, help="support points M (paper: 250)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dds-iters", type=int, default=20, help="iterations of the DDS post-analysis (0: off)")
    ap.add_argument("--round0", action="store_true", help="ordered-cost round under p_bar (paper: h = 0)")
    a = ap.parse_args(argv)
    main(a.template, a.size, a.path, a.N, a.h_rel, a.out, a.support_size, a.rounds, a.dds_iters, a.round0)


if __name__ == "__main__":
    cli()
