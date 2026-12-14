"""Capacity example of Section 2: four variants, four courses of action.

Capacity is bought before demand s on {20,40,...,120} is known; missing
capacity is sourced externally at q per unit and, in some variants, unused
capacity costs h per unit:

    f(x,s) = c * cap(x) + q (s - cap(x))^+ + h (cap(x) - s)^+.

Variants (ambiguity set: KS band of DKW radius around the empirical law):
  A  modules of 20 units, h = 0, N = 20        -> one stochastic solve at the
                                                   closed-form upper-tail law
  B  modules of 60 units, c = 0.65, N = 25     -> retain (margin condition)
  C  divisible capacity, h > 0, N = 20         -> solve the robust problem
                                                   (DVDI = 0 by convexity,
                                                   no common worst law known)
  D  modules of 20 units, h > 0, N = 20        -> DVDI > 0: guaranteed value
                                                   of further observations

The samples are drawn with a fixed seed. Variants A, C and D use the sample
of size 20, variant B the sample of size 25. check_paper_numbers compares the
results with the rounded values stated in Sections 2 to 6 and Table 2.

Usage (from the repository root):
  uv run python examples/capacity_example.py [--json out.json] [--reps R]
Requires numpy and scipy (linprog with HiGHS). The paper values assume the
default --reps 400.
"""
import argparse
import json
import math

import numpy as np
from scipy.optimize import linprog

LEVELS = np.arange(20, 121, 20).astype(float)
P_TRUE = np.array([0.05, 0.15, 0.25, 0.30, 0.15, 0.10])
BETA = 0.1
SEED = 20261025
TOL = 1e-7


def radius(N):
    """DKW-Massart radius of the KS band at error level BETA."""
    return math.sqrt(math.log(2 / BETA) / (2 * N))


def cost_rows(caps, c, q, h):
    cap = np.asarray(caps, float)[:, None]
    s = LEVELS[None, :]
    return c * cap + q * np.maximum(s - cap, 0) + h * np.maximum(cap - s, 0)


def ks_constraints(p_hat, eps):
    n = len(p_hat)
    L = np.tril(np.ones((n - 1, n)))
    F = np.cumsum(p_hat)[:-1]
    return np.vstack([L, -L]), np.concatenate([F + eps, -(F - eps)])


def solve(obj, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return res.fun, res.x


def deev(row, p_hat, eps):
    """max_p row.p over the KS band."""
    A, b = ks_constraints(p_hat, eps)
    n = len(row)
    val, p = solve(-row, A, b, np.ones((1, n)), [1.0], [(0, None)] * n)
    return -val, p


def pdds(F, p_hat, eps):
    """max_p min_i F_i.p over the KS band (LP in (p, t))."""
    A, b = ks_constraints(p_hat, eps)
    K, n = F.shape
    A_ub = np.vstack([np.hstack([A, np.zeros((len(b), 1))]),
                      np.hstack([-F, np.ones((K, 1))])])
    b_ub = np.concatenate([b, np.zeros(K)])
    obj = np.zeros(n + 1); obj[-1] = -1.0
    val, z = solve(obj, A_ub, b_ub, np.hstack([np.ones((1, n)), [[0.0]]]), [1.0],
                   [(0, None)] * n + [(None, None)])
    return -val, z[:n]


def upper_tail_law(p_hat, eps):
    Fbar = np.maximum(np.cumsum(p_hat) - eps, 0.0)
    Fbar[-1] = 1.0
    return np.diff(np.concatenate([[0.0], Fbar]))


def finite_levels(F, caps, p_hat, eps):
    """All levels of the taxonomy for a finite decision set."""
    nom = F @ p_hat
    i_hat = int(np.argmin(nom))
    worst = np.array([deev(F[i], p_hat, eps)[0] for i in range(len(F))])
    i_r = int(np.argmin(worst))
    drp = worst[i_r]
    pd, p_max = pdds(F, p_hat, eps)
    pbar = upper_tail_law(p_hat, eps)
    i_bar = int(np.argmin(F @ pbar))
    return dict(cap_hat=float(caps[i_hat]), cap_R=float(caps[i_r]),
                cap_Pbar=float(caps[i_bar]), RP_hat=float(nom[i_hat]),
                DEEV_hat=float(worst[i_hat]), DRP=float(drp), PDDS=float(pd),
                VDRS=float(worst[i_hat] - drp), DVDI=float(drp - pd),
                third=float(pd - nom[i_hat]), RP_Pbar=float((F @ pbar).min()),
                VDRS_Pbar=float(worst[i_bar] - drp), p_max=p_max.tolist(),
                ordered=bool(np.all(np.diff(F, axis=1) >= -1e-12)),
                delta=0.01 * float(nom[i_hat]))


def radius_bound(F, p_hat, eps):
    """Theorem rates (b) for the KS band: sup_x max(0, V(Delta_x) r - m_x)."""
    nom = F @ p_hat
    i_hat = int(np.argmin(nom))
    b, rho = 0.0, math.inf
    for i in range(len(F)):
        if i == i_hat:
            continue
        V = float(np.abs(np.diff(F[i_hat] - F[i])).sum())
        m = nom[i] - nom[i_hat]
        b = max(b, V * eps - m)
        rho = min(rho, math.inf if V == 0 else m / V)
    return max(b, 0.0), rho


def divisible_levels(c, q, h, p_hat, eps):
    """Variant C: capacity x in [0, 120], exact LPs.

    DRP: min over (x, y, t, u, o) of b.y + t with A^T y + t >= c x + q u + h o,
    u_j >= s_j - x, o_j >= x - s_j, the dual of the inner KS maximization.
    PDDS: for fixed p the expected cost is piecewise linear in x with kinks at
    {0} and the levels, so the inner minimum is over these points.
    """
    A, b = ks_constraints(p_hat, eps)
    n, m = len(LEVELS), len(b)
    # variable order: x, y (m), t, u (n), o (n)
    nv = 1 + m + 1 + 2 * n
    obj = np.zeros(nv); obj[1:1 + m] = b; obj[1 + m] = 1.0
    rows, rhs = [], []
    for j in range(n):
        r = np.zeros(nv)
        r[0] = c
        r[1:1 + m] = -A[:, j]
        r[1 + m] = -1.0
        r[2 + m + j] = q
        r[2 + m + n + j] = h
        rows.append(r); rhs.append(0.0)
        r = np.zeros(nv); r[0] = -1.0; r[2 + m + j] = -1.0
        rows.append(r); rhs.append(-LEVELS[j])
        r = np.zeros(nv); r[0] = 1.0; r[2 + m + n + j] = -1.0
        rows.append(r); rhs.append(LEVELS[j])
    bounds = [(0, LEVELS[-1])] + [(0, None)] * m + [(None, None)] + [(0, None)] * (2 * n)
    drp, z = solve(obj, np.array(rows), np.array(rhs), bounds=bounds)
    x_r = z[0]
    grid = np.concatenate([[0.0], LEVELS])
    F = cost_rows(grid, c, q, h)
    out = finite_levels(F, grid, p_hat, eps)
    assert abs(out["DRP"] - drp) < 1e-6 or out["DRP"] > drp
    i_bar = int(np.argmin(F @ upper_tail_law(p_hat, eps)))
    out.update(DRP=float(drp), cap_R=float(x_r), VDRS=out["DEEV_hat"] - drp,
               DVDI=float(drp - out["PDDS"]),
               VDRS_Pbar=float(deev(F[i_bar], p_hat, eps)[0] - drp))
    return out


def check_paper_numbers(res, reps):
    """Rounded values as stated in the paper (Sections 2 to 6, Table 2)."""
    def same(value, stated, digits):
        assert round(value, digits) == stated, (value, stated)

    assert res["counts_N20"] == [0, 1, 5, 7, 6, 1]   # P_hat of Section 2
    assert res["counts_N25"] == [1, 3, 7, 6, 4, 4]   # P_hat of variant (B)
    same(radius(20), 0.274, 3)
    same(radius(25), 0.245, 3)
    table = {"A": (80, 100, 5.2, 0.0, 17.7), "B": (60, 60, 0.0, 0.0, 24.6),
             "C": (60, 42.2, 9.2, 0.0, 44.9), "D": (60, 40, 7.4, 1.8, 44.9)}
    excess = {"A": 22.8, "B": 24.6, "C": 54.2, "D": 54.2}
    for k, (x_hat, x_r, vdrs, dvdi, third) in table.items():
        r = res[k]
        pct = lambda v: 100 * v / r["RP_hat"]
        same(r["cap_hat"], x_hat, 1)
        same(r["cap_R"], x_r, 1)
        same(pct(r["VDRS"]), vdrs, 1)
        same(abs(pct(r["DVDI"])), dvdi, 1)
        same(pct(r["third"]), third, 1)
        same(pct(r["DEEV_hat"] - r["RP_hat"]), excess[k], 1)
    same(res["B"]["min_critical_radius"], 0.30, 2)
    assert res["B"]["radius_bound_b"] <= res["B"]["delta"]
    same(res["D"]["DVDI"], 0.95, 2)
    for k, stated in (("C", 22), ("D", 20)):
        assert res[k]["cap_Pbar"] == 80.0
        same(100 * res[k]["VDRS_Pbar"] / res[k]["DRP"], stated, 0)
    same_vec = np.round(upper_tail_law(np.array(res["counts_N20"]) / 20, radius(20)), 3)
    assert same_vec.tolist() == [0, 0, 0.026, 0.350, 0.300, 0.324], same_vec
    if reps == 400:
        share = res["B_share_N25"]
        same(100 * share["coarse"]["certified"], 97.5, 1)
        same(100 * share["fine"]["certified"], 0.25, 2)
        same(100 * share["fine"]["vdrs_within_delta"], 21, 0)
        assert share["coarse"]["certified"] == share["coarse"]["vdrs_within_delta"]
        g = res["data_gain"]["D_truth_Pmax"]
        same(-g[100]["median"], 2.6, 1)
        same(-g[2000]["median"], 0.23, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    z20 = rng.multinomial(20, P_TRUE)
    z25 = rng.multinomial(25, P_TRUE)
    p20, p25 = z20 / 20, z25 / 25
    res = {"counts_N20": z20.tolist(), "counts_N25": z25.tolist()}

    fine = dict(caps=np.arange(0, 121, 20.0), c=0.5, q=1.0)
    coarse = dict(caps=np.array([0.0, 60.0, 120.0]), c=0.65, q=1.0)
    fine_b = dict(caps=np.arange(0, 121, 20.0), c=0.65, q=1.0)

    def finite(design, h, p_hat, N):
        F = cost_rows(design["caps"], design["c"], design["q"], h)
        out = finite_levels(F, design["caps"], p_hat, radius(N))
        out["radius_bound_b"], out["min_critical_radius"] = radius_bound(F, p_hat, radius(N))
        out.update(N=N, eps=radius(N), true_costs=(F @ P_TRUE).round(3).tolist())
        return out

    H = 1.7
    res["A"] = finite(fine, 0.0, p20, 20)
    res["B"] = finite(coarse, 0.0, p25, 25)
    res["C"] = divisible_levels(0.5, 1.0, H, p20, radius(20))
    res["C"].update(N=20, eps=radius(20))
    res["D"] = finite(fine, H, p20, 20)

    # evaluation of the decisions under the data-generating law
    grid = np.concatenate([[0.0], LEVELS])
    for k, h in (("A", 0.0), ("C", H), ("D", H)):
        rp_true = float((cost_rows(grid, 0.5, 1.0, h) @ P_TRUE).min())
        cost = lambda x: float(cost_rows([x], 0.5, 1.0, h)[0] @ P_TRUE)
        res[k].update(RP_true=rp_true,
                      regret_true_hat=cost(res[k]["cap_hat"]) - rp_true,
                      regret_true_R=cost(res[k]["cap_R"]) - rp_true,
                      guarantee_minus_RP_true=res[k]["DRP"] - rp_true)

    # B as a property of the problem: share of samples of size 25 in which the
    # radius bound certifies retain, fine versus coarse modules
    srng = np.random.default_rng(SEED + 1)
    share = {}
    for name, design in (("fine", fine_b), ("coarse", coarse)):
        F = cost_rows(design["caps"], design["c"], design["q"], 0.0)
        cert = zero = 0
        for _ in range(args.reps):
            p = srng.multinomial(25, P_TRUE) / 25
            bb, _ = radius_bound(F, p, radius(25))
            cert += bb <= 0.01 * (F @ p).min() + 1e-12
            L = finite_levels(F, design["caps"], p, radius(25))
            zero += L["VDRS"] <= L["delta"] + 1e-12
        share[name] = dict(certified=cert / args.reps, vdrs_within_delta=zero / args.reps)
    res["B_share_N25"] = share

    # D: value of further observations for the guarantee. Streams continue the
    # sample of size 20; truth P_TRUE or the PDDS maximizer of the N=20 set.
    F_D = cost_rows(fine["caps"], 0.5, 1.0, H)
    F_A = cost_rows(fine["caps"], 0.5, 1.0, 0.0)
    drng = np.random.default_rng(SEED + 2)
    sizes = [20, 100, 500, 2000]
    gain = {}
    F_C = cost_rows(grid, 0.5, 1.0, H)
    pmax_C = np.clip(pdds(F_C, p20, radius(20))[1], 0, None)
    for label, F, truth in (("D_truth_Pstar", F_D, P_TRUE),
                            ("C_truth_Pmax", F_C, pmax_C),
                            ("D_truth_Pmax", F_D, np.clip(res["D"]["p_max"], 0, None)),
                            ("A_truth_Pstar", F_A, P_TRUE),
                            ("A_truth_Pbar", F_A, upper_tail_law(p20, radius(20)))):
        truth = truth / truth.sum()
        if label.startswith("C"):
            drp = lambda p, e: divisible_levels(0.5, 1.0, H, p, e)["DRP"]
        else:
            drp = lambda p, e, F=F: finite_levels(F, fine["caps"], p, e)["DRP"]
        drp20 = drp(p20, radius(20))
        g = {N: [] for N in sizes[1:]}
        for _ in range(args.reps // 4):
            extra = drng.multinomial(1, truth, size=sizes[-1] - 20).argmax(axis=1)
            for N in sizes[1:]:
                z = z20 + np.bincount(extra[:N - 20], minlength=len(LEVELS))
                g[N].append(drp20 - drp(z / N, radius(N)))
        gain[label] = {N: dict(median=float(np.median(v)), q10=float(np.quantile(v, 0.1)),
                               q90=float(np.quantile(v, 0.9))) for N, v in g.items()}
        gain[label]["limit"] = float(drp20 - (F @ truth).min())
    res["data_gain"] = gain

    # checks
    A, D, C = res["A"], res["D"], res["C"]
    assert A["ordered"] and abs(A["DVDI"]) < TOL and abs(A["RP_Pbar"] - A["DRP"]) < TOL
    assert abs(C["DVDI"]) < 1e-6, C["DVDI"]
    assert not D["ordered"] and D["DVDI"] > D["delta"]
    assert abs(gain["D_truth_Pmax"]["limit"] - D["DVDI"]) < 1e-6
    assert abs(gain["C_truth_Pmax"]["limit"]) < 1e-6
    assert abs(gain["A_truth_Pbar"]["limit"]) < 1e-6
    check_paper_numbers(res, args.reps)
    print(json.dumps(res, indent=1, default=float))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
