"""Instances, fixed-design worst-case evaluation and weighted SAA for the facility location models of
Liu, Saldanha-da-Gama, Wang, Mao (IJOC 2022), using the authors' routines from
scripts/Solution_DRO_SDRO_SAA/Func_DRO_SDRO_SAA.py unchanged.

Instance names:
  sec61_K1         Section 6.1 DRO (one state); nominal law = 36 samples, uniform
  sec61_K4         Section 6.1 S-DRO (4 quarters, p_k = 1/4); nominal = 4 blocks of 9 samples
  ap_I<i>_J<j>_K<k> Algorithm_Performance instances; no samples, nominal = Dirac at dbar_k per state
The ambiguity set is the state-wise set of the authors: P = sum_k p_k P_k, P_k supported on
{A_k d <= b_k}, mean in [d^-_k, d^+_k], E||Sigma_k (d - dbar_k)|| <= sigma_k.
"""
import os
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

REPO = os.path.abspath(os.environ.get("LIU_REPO", os.path.join(os.path.dirname(__file__), "upstream")))
sys.path.insert(0, os.path.join(REPO, "scripts", "Solution_DRO_SDRO_SAA"))
import Func_DRO_SDRO_SAA as F  # noqa: E402
import importlib.util  # noqa: E402


def snbd_module(I, J):
    """The authors' S-NBD module for instance size (I, J) (tighter big-M constants in SP_MICP)."""
    path = os.path.join(REPO, "scripts", "Algorithm_Performance", f"Capacitated_I_{I}_J_{J}", f"Func_S_NBD_I_{I}_J_{J}.py")
    spec = importlib.util.spec_from_file_location(f"snbd_I{I}_J{J}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(name):
    d61 = os.path.join(REPO, "data", "Solution_DRO_SDRO_SAA")
    if name.startswith("sec61"):
        I, J = 10, 20
        P = F.read_xlsx(os.path.join(d61, "Parameters.xlsx"))
        m = dict(I=I, J=J, c=P["transportation_cost"], r=P["penalty"].reshape(J), q=P["capacity"].reshape(I),
                 f=P["fixed_cost"].reshape(I))
        X = F.read_xlsx(os.path.join(d61, "Parameters_SAA.xlsx"))["demand"].T
        if name == "sec61_K1":
            D = F.read_xlsx(os.path.join(d61, "Parameters_DRO.xlsx"))
            m.update(K=1, A=D["Matrix_A"].reshape(2 * J, J, 1), b=D["Vector_b"].reshape(2 * J, 1),
                     dbar=D["d_bar"].reshape(J, 1), dp=D["d_plus"].reshape(J, 1), dm=D["d_minus"].reshape(J, 1),
                     Sig=D["Covariance"].reshape(J, J, 1), sigma=D["sigma"].reshape(1), p=D["p"].reshape(1))
            m.update(points=X, weights=np.full(X.shape[1], 1.0 / X.shape[1]))
        elif name == "sec61_K4":
            D = F.read_xlsx(os.path.join(d61, "Parameters_SDRO.xlsx"))
            K = 4
            m.update(K=K, A=np.stack([D[f"Matrix_A_{k + 1}"] for k in range(K)], axis=2), b=D["Vector_b"],
                     dbar=D["d_bar"], dp=D["d_plus"], dm=D["d_minus"],
                     Sig=np.stack([D[f"Covariance_{k + 1}"] for k in range(K)], axis=2),
                     sigma=D["sigma"].reshape(K), p=D["p"].reshape(K))
            m.update(points=X, weights=np.full(X.shape[1], 1.0 / X.shape[1]))
        else:
            raise ValueError(name)
    elif name.startswith("ap_"):
        _, i, j, k = name.split("_")
        I, J, K = int(i[1:]), int(j[1:]), int(k[1:])
        o = np.load(os.path.join(REPO, "data", "Algorithm_Performance", f"Capacitated_I_{I}_J_{J}",
                                 f"Capacitated_I_{I}_J_{J}_K_{K}.npy"), allow_pickle=True).item()
        m = dict(I=I, J=J, K=K, c=o["transportation_cost"], r=o["penalty"].reshape(J), q=o["capacity"].reshape(I),
                 f=o["fixed_cost"].reshape(I), A=o["A"].reshape(2 * J, J, K), b=o["b"].reshape(2 * J, K),
                 dbar=o["d_bar"].reshape(J, K), dp=o["d_plus"].reshape(J, K), dm=o["d_minus"].reshape(J, K),
                 Sig=o["COV_inverse_sqrt"].reshape(J, J, K), sigma=o["sigma"].reshape(K), p=o["p"].reshape(K))
        m.update(points=m["dbar"].copy(), weights=m["p"].copy())
    else:
        raise ValueError(name)
    m["name"] = name
    m["FS"] = snbd_module(m["I"], m["J"])
    return m


def deev(y, m, rel_tol=1e-6, max_iter=1000, pool=None):
    """Bounds LB <= DEEV(y) <= UB by the authors' constraint generation with y fixed (restricted master
    fix_y_RMP and separation SP_MICP of their S-NBD module), and a worst-case law (points J x n, weights n)
    of the restricted problem (Q_G), which lies in the ambiguity set.
    Returns (LB, UB, points, weights, iterations, wall time, solver time); solver time is the sum of the
    Gurobi runtimes, the time measure of the authors' published results.
    pool: optional dict {"nu": J x L, "lam": I x L} of dual extreme points of the recourse LP. Its dual
    feasible set does not depend on y, so points found for one design are valid cuts for every design;
    the pool is updated in place (warm start across designs).
    Tolerance: UB uses the objective value of SP_MICP as returned by the authors' routine (Gurobi default
    MIPGap 1e-4), so UB is exact up to that relative tolerance of the separation value."""
    t0 = time.perf_counter()
    FS = m["FS"]
    I, J, K = m["I"], m["J"], m["K"]
    M_k = 2 * J
    if pool is not None and "nu" in pool:
        nu_hat, lam_hat = pool["nu"], pool["lam"]
    else:
        nu_hat, lam_hat = FS.ini_e_points(I, J, J, m["c"], m["r"])
    UB = np.inf
    ts = 0.0
    for it in range(1, max_iter + 1):
        L = nu_hat.shape[1]
        LB, alpha, bu, bl, rho, rt = FS.fix_y_RMP(y, I, J, K, L, M_k, m["A"], m["b"], m["Sig"], m["dbar"], m["dp"],
                                                m["dm"], m["sigma"], nu_hat, lam_hat, m["f"], m["p"], m["q"], m["r"])
        ts += rt
        ub = float(np.dot(m["f"], y))
        new = []
        for k in range(K):
            bu_k, bl_k = np.array(bu.select("*", k)), np.array(bl.select("*", k))
            rho_k = np.array(rho.select(k))
            Om, _, _, rt, d_hat = FS.SP_MICP(I, J, K, M_k, y, bu_k, bl_k, rho_k, m["A"][:, :, k], m["b"][:, k],
                                           m["Sig"][:, :, k], m["dbar"][:, k], m["c"], m["r"], m["q"])
            ts += rt
            ub += m["p"][k] * (Om + bu_k @ m["dp"][:, k] - bl_k @ m["dm"][:, k] + rho_k[0] * m["sigma"][k])
            if alpha[k] < Om - 0.1:
                new.append(np.array(d_hat))
        UB = min(UB, ub)
        if not new or UB - LB <= rel_tol * abs(UB):
            break
        for d_hat in new:
            nu_new, lam_new, _, rt = FS.Q_LP(y, d_hat, m["q"], I, J, m["c"], m["r"])
            ts += rt
            nu_hat = np.column_stack((nu_hat, np.array(nu_new)))
            lam_hat = np.column_stack((lam_hat, np.array(lam_new)))
    if pool is not None:
        pool["nu"], pool["lam"] = nu_hat, lam_hat
    L = nu_hat.shape[1]
    pts, wts = [], []
    for k in range(K):
        _, _, rt, zeta, eta = F.Q_G(I, J, L, M_k, m["A"][:, :, k], m["b"][:, k], m["Sig"][:, :, k], m["dbar"][:, k],
                                   m["dp"][:, k], m["dm"][:, k], m["sigma"][k], nu_hat, lam_hat, m["q"], m["r"], y)
        ts += rt
        keep = zeta > 1e-8
        pts.append(eta[:, keep] / zeta[keep])
        wts.append(m["p"][k] * zeta[keep] / zeta[keep].sum())
    return LB, UB, np.column_stack(pts), np.concatenate(wts), it, time.perf_counter() - t0, ts


def weighted_saa(points, weights, m, mipgap=1e-6):
    """min_y f'y + sum_n w_n Q(y, d_n): returns (UB, LB, y, wall time, solver time)."""
    I, J = m["I"], m["J"]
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
    return mod.ObjVal, mod.ObjBound, yv, time.perf_counter() - t0, mod.Runtime


def label(y):
    return "_".join(str(i + 1) for i in range(len(y)) if y[i] > 0.5)


def in_set(points, weights, m, tol=1e-6):
    """Checks that a law sum_n w_n delta_{d_n} with states assigned by order (sec61: blocks; ap: one point
    per state) lies in the state-wise set; used for the nominal laws only."""
    K, J = m["K"], m["J"]
    N = points.shape[1]
    per = N // K
    ok = True
    for k in range(K):
        X = points[:, k * per:(k + 1) * per]
        ok &= np.all(m["A"][:, :, k] @ X <= m["b"][:, k][:, None] + tol)
        mu = X.mean(1)
        ok &= np.all(mu >= m["dm"][:, k] - tol) and np.all(mu <= m["dp"][:, k] + tol)
        disp = np.mean(np.linalg.norm(m["Sig"][:, :, k] @ (X - m["dbar"][:, k][:, None]), axis=0))
        ok &= disp <= m["sigma"][k] * (1 + 1e-6) + tol
    return bool(ok)
