"""Upper bound on DDS = sup_P min_y E_P[cost(y, d)] for the facility location models of Liu et al., and with
it a lower bound on DVDI = DRP - DDS (Proposition saddle-test (iii) and the restricted master problem of
Section 5 of the paper).

For designs y_1..y_n and weights lam in the simplex,
    DDS <= max_P min_j E_P c_j <= sup_P E_P[sum_j lam_j c_j(d)] =: phi(lam),   c_j(d) = f'y_j + Q(y_j, d),
for every lam. phi(lam) is computed like DEEV of one design (constraint generation on the authors' dual
of the moment problem), with two changes: a cut is a tuple of dual extreme points, one per design, and the
separation problem embeds the KKT conditions of all n recourse LPs (big-M, as in the authors' SP_MICP).
Upper bounds use the MICP best bound, so they stay valid when a MICP stops at its MIP gap.

Usage: uv run python dds_liu.py <instance> <DRP lower bound> <design 1> <design 2> [...]
       designs as 1-based site lists, e.g. 2,5,9,10
"""
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

import liu_common as C

F = C.F


def _pieces(tuples, Y, lam, m):
    """(g, h) of each cut tuple for the weights lam: g'd + h <= sum_j lam_j Q(y_j, d)."""
    G, H = [], []
    for tup in tuples:
        g = sum(lam[j] * (m["r"] - tup[j][0]) for j in range(len(Y)))
        h = -sum(lam[j] * float(np.dot(m["q"] * Y[j], tup[j][1])) for j in range(len(Y)))
        G.append(g); H.append(h)
    return np.array(G).T, np.array(H)


def _rmp(G, H, m, fixed):
    """Restricted dual of sup_P E_P[max_l g_l'd + h_l] (state-wise), plus the constant `fixed`."""
    J, K = m["J"], m["K"]
    L = len(H)
    mod = gp.Model("rmp"); mod.Params.OutputFlag = 0
    al = mod.addVars(K, lb=-GRB.INFINITY)
    bu = mod.addVars(J, K, lb=0.0); bl = mod.addVars(J, K, lb=0.0); rho = mod.addVars(K, lb=0.0)
    xi = mod.addVars(2 * J, L, K, lb=0.0); ph = mod.addVars(J, L, K, lb=-GRB.INFINITY)
    for k in range(K):
        A, b, S, db = m["A"][:, :, k], m["b"][:, k], m["Sig"][:, :, k], m["dbar"][:, k]
        Sd = S @ db
        for l in range(L):
            mod.addConstr(al[k] - gp.quicksum(b[i] * xi[i, l, k] for i in range(2 * J))
                          + gp.quicksum(Sd[i] * ph[i, l, k] for i in range(J)) >= H[l])
            for j in range(J):
                mod.addConstr(gp.quicksum(A[i, j] * xi[i, l, k] for i in range(2 * J))
                              - gp.quicksum(S[i, j] * ph[i, l, k] for i in range(J))
                              + bu[j, k] - bl[j, k] >= G[j, l])
            mod.addQConstr(gp.quicksum(ph[i, l, k] * ph[i, l, k] for i in range(J)) <= rho[k] * rho[k])
    mod.setObjective(fixed + gp.quicksum(m["p"][k] * (al[k] + gp.quicksum(m["dp"][j, k] * bu[j, k] - m["dm"][j, k] * bl[j, k]
                                                                         for j in range(J)) + m["sigma"][k] * rho[k])
                                         for k in range(K)), GRB.MINIMIZE)
    mod.optimize()
    return (mod.ObjVal, [al[k].X for k in range(K)],
            np.array([[bu[j, k].X for k in range(K)] for j in range(J)]),
            np.array([[bl[j, k].X for k in range(K)] for j in range(J)]), [rho[k].X for k in range(K)])


def _separate(Y, lam, beta, rho, k, m):
    """max over the box of state k of sum_j lam_j Q(y_j, d) - beta'd - rho ||Sigma(d - dbar)||: (value, bound, d)."""
    I, J = m["I"], m["J"]
    c, r, q = m["c"], m["r"], m["q"]
    A, b, S, db = m["A"][:, :, k], m["b"][:, k], m["Sig"][:, :, k], m["dbar"][:, k]
    dmax = np.max([b[i] / A[i].max() for i in range(2 * J) if A[i].max() > 0])
    M = max(max(float(np.max(q * y)) for y in Y), dmax, float(np.max(np.maximum(2 * (r - c), 0)) - np.min(np.minimum(r - c, 0))))
    mod = gp.Model("sep"); mod.Params.OutputFlag = 0; mod.Params.MIPGap = 1e-6
    d = mod.addVars(J, lb=0.0); w = mod.addVar(lb=0.0); dp_ = mod.addVars(J, lb=-GRB.INFINITY)
    for i in range(2 * J):
        mod.addConstr(gp.quicksum(A[i, j] * d[j] for j in range(J)) <= b[i])
    for i in range(J):
        mod.addConstr(dp_[i] == gp.quicksum(S[i, j] * (d[j] - db[j]) for j in range(J)))
    mod.addQConstr(gp.quicksum(dp_[i] * dp_[i] for i in range(J)) <= w * w)
    obj = -gp.quicksum(beta[j] * d[j] for j in range(J)) - rho * w
    for n, y in enumerate(Y):
        x = mod.addVars(I, J, lb=0.0); nu = mod.addVars(J, lb=0.0); mu = mod.addVars(I, lb=0.0)
        p1 = mod.addVars(J, vtype=GRB.BINARY); p2 = mod.addVars(I, vtype=GRB.BINARY); p3 = mod.addVars(I, J, vtype=GRB.BINARY)
        for j in range(J):
            mod.addConstr(x.sum("*", j) <= d[j])
            mod.addConstr(d[j] - x.sum("*", j) <= M * (1 - p1[j]))
            mod.addConstr(nu[j] <= M * p1[j])
        for i in range(I):
            mod.addConstr(x.sum(i, "*") <= q[i] * y[i])
            mod.addConstr(q[i] * y[i] - x.sum(i, "*") <= M * (1 - p2[i]))
            mod.addConstr(mu[i] <= M * p2[i])
            for j in range(J):
                mod.addConstr(nu[j] + mu[i] - r[j] + c[i, j] >= 0)
                mod.addConstr(x[i, j] <= M * (1 - p3[i, j]))
                mod.addConstr(nu[j] + mu[i] - r[j] + c[i, j] <= M * p3[i, j])
        obj += lam[n] * (gp.quicksum((c[i, j] - r[j]) * x[i, j] for i in range(I) for j in range(J))
                         + gp.quicksum(r[j] * d[j] for j in range(J)))
    mod.setObjective(obj, GRB.MAXIMIZE)
    mod.optimize()
    return mod.ObjVal, mod.ObjBound, np.array([d[j].X for j in range(J)])


def phi(Y, lam, m, tuples=None, rel_tol=1e-6, max_iter=300):
    """Bounds LB <= phi(lam) <= UB; returns (LB, UB, tuples) so that cuts can be reused for other lam."""
    I, J, K = m["I"], m["J"], m["K"]
    if tuples is None:
        nu0, mu0 = F.ini_e_points(I, J, 1, m["c"], m["r"])
        tuples = [[(nu0[:, 0], mu0[:, 0]) for _ in Y]]
    fixed = sum(lam[j] * float(np.dot(m["f"], Y[j])) for j in range(len(Y)))
    UB = np.inf
    for it in range(max_iter):
        G, H = _pieces(tuples, Y, lam, m)
        LB, al, bu, bl, rho = _rmp(G, H, m, fixed)
        ub = fixed
        new = []
        for k in range(K):
            val, bnd, dh = _separate(Y, lam, bu[:, k] - bl[:, k], rho[k], k, m)
            ub += m["p"][k] * (bnd + bu[:, k] @ m["dp"][:, k] - bl[:, k] @ m["dm"][:, k] + rho[k] * m["sigma"][k])
            if val > al[k] + 1e-6 * max(1.0, abs(al[k])):
                new.append(dh)
        UB = min(UB, ub)
        if not new or UB - LB <= rel_tol * abs(UB):
            break
        for dh in new:
            tup = []
            for y in Y:
                nu, mu, _, _ = F.Q_LP(y, dh, m["q"], I, J, m["c"], m["r"])
                tup.append((np.array(nu), np.array(mu)))
            tuples.append(tup)
    return LB, UB, tuples


def worst_law(Y, lam, m, tuples):
    """Worst-case law of the mixture sum_j lam_j c_j for the cuts `tuples` (primal of the restricted dual):
    points (J x n) and weights (n); it lies in the ambiguity set."""
    J, K = m["J"], m["K"]
    G, H = _pieces(tuples, Y, lam, m)
    L = len(H)
    pts, wts = [], []
    for k in range(K):
        A, b, S, db = m["A"][:, :, k], m["b"][:, k], m["Sig"][:, :, k], m["dbar"][:, k]
        mod = gp.Model("primal"); mod.Params.OutputFlag = 0
        ze = mod.addVars(L, lb=0.0); et = mod.addVars(J, L, lb=0.0)
        ps = mod.addVars(J, L, lb=-GRB.INFINITY); ga = mod.addVars(L, lb=0.0)
        mod.addConstr(ze.sum() == 1)
        for j in range(J):
            mod.addConstr(et.sum(j, "*") <= m["dp"][j, k]); mod.addConstr(et.sum(j, "*") >= m["dm"][j, k])
        for l in range(L):
            for i in range(2 * J):
                mod.addConstr(gp.quicksum(A[i, j] * et[j, l] for j in range(J)) <= b[i] * ze[l])
            for i in range(J):
                mod.addConstr(ps[i, l] == gp.quicksum(S[i, j] * et[j, l] for j in range(J)) - (S[i] @ db) * ze[l])
            mod.addQConstr(gp.quicksum(ps[i, l] * ps[i, l] for i in range(J)) <= ga[l] * ga[l])
        mod.addConstr(ga.sum() <= m["sigma"][k])
        mod.setObjective(gp.quicksum(G[j, l] * et[j, l] for j in range(J) for l in range(L))
                         + gp.quicksum(H[l] * ze[l] for l in range(L)), GRB.MAXIMIZE)
        mod.optimize()
        z = np.array([ze[l].X for l in range(L)]); keep = z > 1e-8
        E = np.array([[et[j, l].X for l in range(L)] for j in range(J)])
        pts.append(E[:, keep] / z[keep]); wts.append(m["p"][k] * z[keep] / z[keep].sum())
    return np.column_stack(pts), np.concatenate(wts)


def restricted_master(Y, m, drp_lo, rounds=5, verbose=True):
    """Section 5 of the paper: DDS_hi = min_lam phi(lam) over the designs Y; a stochastic solve at the worst
    law of the best mixture adds a design and a lower bound on DDS. Returns the history."""
    hist = []
    dds_lo = -np.inf
    for it in range(rounds):
        best, lam, t = dds_upper(Y, m, verbose=False)
        _, _, tuples = phi(Y, lam, m)
        P, w = worst_law(Y, lam, m, tuples)
        ub, lb, ynew, _, _ = C.weighted_saa(P, w, m)
        dds_lo = max(dds_lo, lb)
        hist.append(dict(n_designs=len(Y), DDS_hi=best, DDS_lo=dds_lo, DVDI_lo=drp_lo - best, y_new=C.label(ynew),
                         lam=np.round(lam, 4).tolist(), t=t))
        if verbose:
            print(f"  master {it}: {len(Y)} designs, DDS in [{dds_lo:.2f}, {best:.2f}], DVDI >= {drp_lo - best:.2f}, "
                  f"new design {C.label(ynew)}, lam {np.round(lam, 3)}, {t:.0f}s", flush=True)
        if any(np.array_equal(ynew, y) for y in Y):
            break
        Y = Y + [ynew]
    return hist


def dds_upper(Y, m, iters=25, verbose=True):
    """min over lam of the upper bound on phi(lam); golden section for two designs, else coordinate passes."""
    t0 = time.perf_counter()
    tuples = None
    cache = {}

    def ub(lam):
        nonlocal tuples
        key = tuple(np.round(lam, 10))
        if key not in cache:
            lo, hi, tuples = phi(Y, lam, m, tuples)
            cache[key] = (lo, hi)
            if verbose:
                print(f"  lam {np.round(lam, 4)} phi in [{lo:.2f}, {hi:.2f}]  t {time.perf_counter() - t0:.0f}s", flush=True)
        return cache[key][1]

    n = len(Y)
    lam = np.full(n, 1.0 / n)
    best = ub(lam)
    for _ in range(2 if n > 2 else 1):
        for a in range(n - 1):
            for bidx in range(a + 1, n):        # golden section along e_a - e_b
                tot = lam[a] + lam[bidx]
                def at(s):
                    l2 = lam.copy(); l2[a] = s * tot; l2[bidx] = (1 - s) * tot
                    return l2
                lo_s, hi_s = 0.0, 1.0
                for _ in range(iters):
                    m1, m2 = lo_s + 0.382 * (hi_s - lo_s), lo_s + 0.618 * (hi_s - lo_s)
                    if ub(at(m1)) <= ub(at(m2)):
                        hi_s = m2
                    else:
                        lo_s = m1
                cand = at((lo_s + hi_s) / 2)
                if ub(cand) < best:
                    best, lam = ub(cand), cand
    return best, lam, time.perf_counter() - t0


if __name__ == "__main__":
    m = C.load(sys.argv[1])
    drp_lo = float(sys.argv[2])
    Y = []
    for s in sys.argv[3:]:
        y = np.zeros(m["I"])
        for t in s.split(","):
            y[int(t) - 1] = 1
        Y.append(y)
    best, lam, t = dds_upper(Y, m)
    print(f"RESULT {sys.argv[1]} designs {sys.argv[3:]}: DDS <= {best:.2f} at lam {np.round(lam, 4)}; "
          f"DVDI >= {drp_lo - best:.2f} ({100 * (drp_lo - best) / drp_lo:.3f} percent of DRP); time {t:.0f}s")
