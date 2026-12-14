"""Worst-case expected cost DEEV(y) of a fixed location design y for the DRO model (K = 1) of
Liu et al. (2022), Section 6.1, by the authors' constraint generation with y fixed:
restricted dual (fix_y_RMP, an SOCP) gives a lower bound, the separation MICP (SP_MICP) gives an
upper bound and a new dual extreme point (Q_LP). Also returns a worst-case discrete law of the
restricted problem (Q_G), which lies in the ambiguity set.

Usage: uv run python eval_fixed_y.py <authors' repository> <y as comma list of open sites, 1-based> [rel_tol]
"""
import os
import sys
import time

import numpy as np

repo = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(repo, "scripts", "Solution_DRO_SDRO_SAA"))
import Func_DRO_SDRO_SAA as F  # noqa: E402

I, J = 10, 20
M_k = 2 * J
data = os.path.join(repo, "data", "Solution_DRO_SDRO_SAA")


def load():
    P = F.read_xlsx(os.path.join(data, "Parameters.xlsx"))
    D = F.read_xlsx(os.path.join(data, "Parameters_DRO.xlsx"))
    m = dict(c=P["transportation_cost"], r=P["penalty"].reshape(J), q=P["capacity"].reshape(I),
             f=P["fixed_cost"].reshape(I), A=D["Matrix_A"].reshape(M_k, J, 1), b=D["Vector_b"],
             dbar=D["d_bar"], dp=D["d_plus"], dm=D["d_minus"], Sig=D["Covariance"].reshape(J, J, 1),
             sigma=D["sigma"][0], p=D["p"][0])
    return m


def deev(y, m, rel_tol=1e-4, max_iter=500, verbose=True):
    """Bounds LB <= DEEV(y) <= UB and a worst-case law (points, weights) of the restricted problem."""
    t0 = time.perf_counter()
    K = 1
    nu_hat, lam_hat = F.ini_e_points(I, J, J, m["c"], m["r"])
    UB = np.inf
    for it in range(1, max_iter + 1):
        L = nu_hat.shape[1]
        LB, alpha, bu, bl, rho, _ = F.fix_y_RMP(y, I, J, K, L, M_k, m["A"], m["b"], m["Sig"], m["dbar"], m["dp"],
                                                m["dm"], m["sigma"], nu_hat, lam_hat, m["f"], m["p"], m["q"], m["r"])
        bu_k, bl_k = np.array(bu.select("*", 0)), np.array(bl.select("*", 0))
        rho_k = np.array(rho.select(0))
        Om, _, _, _, d_hat = F.SP_MICP(I, J, K, M_k, y, bu_k, bl_k, rho_k, m["A"][:, :, 0], m["b"][:, 0],
                                       m["Sig"][:, :, 0], m["dbar"][:, 0], m["c"], m["r"], m["q"])
        ub = float(np.dot(m["f"], y) + m["p"][0] * (Om + bu_k @ m["dp"][:, 0] - bl_k @ m["dm"][:, 0]
                                                   + rho_k[0] * m["sigma"][0]))
        UB = min(UB, ub)
        if verbose:
            print(f"  it {it:3d} L {L:4d} LB {LB:.2f} UB {UB:.2f} gap {(UB - LB) / UB:.2e} "
                  f"t {time.perf_counter() - t0:.1f}s", flush=True)
        if alpha[0] >= Om - 0.1 or (UB - LB) <= rel_tol * abs(UB):
            break
        nu_new, lam_new, _, _ = F.Q_LP(y, np.array(d_hat), m["q"], I, J, m["c"], m["r"])
        nu_hat = np.column_stack((nu_hat, np.array(nu_new)))
        lam_hat = np.column_stack((lam_hat, np.array(lam_new)))
    L = nu_hat.shape[1]
    _, _, _, zeta, eta = F.Q_G(I, J, L, M_k, m["A"][:, :, 0], m["b"][:, 0], m["Sig"][:, :, 0], m["dbar"][:, 0],
                               m["dp"][:, 0], m["dm"][:, 0], m["sigma"][0], nu_hat, lam_hat, m["q"], m["r"], y)
    keep = zeta > 1e-8
    points = eta[:, keep] / zeta[keep]
    return LB, UB, points, zeta[keep], it, time.perf_counter() - t0


if __name__ == "__main__":
    m = load()
    y = np.zeros(I)
    for s in sys.argv[2].split(","):
        y[int(s) - 1] = 1
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
    LB, UB, pts, w, it, t = deev(y, m, tol)
    print(f"RESULT y {sys.argv[2]} DEEV in [{LB:.2f}, {UB:.2f}] iters {it} time {t:.1f}s "
          f"law: {len(w)} points, weight sum {w.sum():.6f}")
