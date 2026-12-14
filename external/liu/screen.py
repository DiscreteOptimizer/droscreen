"""Screening tests of the paper (Proposition fast-screen) on the facility location instances of Liu et al.

  x_hat   weighted SAA at the nominal law (liu_common.load)
  p_k     worst-case law of the newest candidate (rule alt), y_k weighted SAA at p_k
  U_k     = DEEV^+(x_hat) - max_j RP^-(p_j)            >= VDRS(x_hat) + DVDI
  L_k     = max(0, DEEV^-(x_hat) - min_j DEEV^+(y_j))  <= VDRS(x_hat)
  Gap_k   = min_j DEEV^+(y_j) - max_j RP^-(p_j)        >= VDRS(y_best) + DVDI
Times: t_* wall clock, s_* sum of Gurobi runtimes (the measure of the authors' published times).
For ap_* instances the published exact solves (S-NBD, BD) give the reference value and the time until
UB - LB <= delta RP(hat P) for delta = 1 and 0.1 percent (from the authors' per-iteration records).

Usage: uv run python screen.py <instance> <rounds> <out.csv> [overall wall-clock limit in s]
"""
import csv
import os
import signal
import sys
import time

import numpy as np
from openpyxl import load_workbook

import liu_common as C


def published(name, rp_hat):
    _, i, j, k = name.split("_")
    out = {}
    for alg in ("S_NBD", "BD"):
        f = os.path.join(C.REPO, "results", "Algorithm_Performance", f"Capacitated_I_{i[1:]}_J_{j[1:]}",
                         f"Result_{alg}_I_{i[1:]}_J_{j[1:]}_K_{k[1:]}.xlsx")
        if not os.path.isfile(f):
            continue
        wb = load_workbook(f)
        col = {s: [r[0] for r in wb[s].iter_rows(values_only=True)] for s in wb.sheetnames}
        rt_key = next(s for s in col if s.startswith("Runtime") and not s.startswith("Runtime_each"))  # "Runtimel" in some files
        rt, ub, lb = col[rt_key], col["Upper_Bound"], col["Lower_Bound"]
        out[f"{alg}_UB"], out[f"{alg}_LB"], out[f"{alg}_time"] = ub[-1], lb[-1], rt[-1]
        for tag, d in (("1", 0.01), ("01", 0.001)):
            t = next((rt[n] for n in range(len(rt)) if ub[n] - lb[n] <= d * abs(rp_hat)), float("inf"))
            out[f"{alg}_t_gap{tag}"] = t
    return out


class TimeLimit(Exception):
    pass


def main(name, rounds, out, limit=float("inf")):
    """Test with an overall wall-clock limit (SIGALRM; it fires between Gurobi calls, so a run can
    overshoot by one solve). At the limit the row keeps the completed rounds and status=timelimit."""
    def alarm(*_):
        raise TimeLimit()

    signal.signal(signal.SIGALRM, alarm)
    t_start = time.perf_counter()
    if limit < float("inf"):
        signal.setitimer(signal.ITIMER_REAL, limit)
    m = C.load(name)
    row = dict(instance=name, I=m["I"], J=m["J"], K=m["K"], status="done", limit=limit)
    try:
        _run(m, name, rounds, row)
    except TimeLimit:
        row["status"] = "timelimit"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row["t_total"] = time.perf_counter() - t_start
    if name.startswith("ap_") and "RP_hat" in row:
        row.update(published(name, row["RP_hat"]))
    new = not os.path.isfile(out)
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    print("ROW", row, flush=True)


def _run(m, name, rounds, row):
    RP_hat, RP_hat_lb, y_hat, t_saa, s_saa = C.weighted_saa(m["points"], m["weights"], m)
    row.update(y_hat=C.label(y_hat), RP_hat=RP_hat, RP_hat_lb=RP_hat_lb, t_saa=t_saa, s_saa=s_saa)
    pool = {} if os.environ.get("LIU_POOL", "1") == "1" else None
    lo_hat, hi_hat, pts, w, it_hat, t_eval, s_eval = C.deev(y_hat, m, pool=pool)
    row.update(DEEV_hat_lo=lo_hat, DEEV_hat_hi=hi_hat, t_eval=t_eval, it_eval=it_hat, s_eval=s_eval)
    RP_lo, best_hi, t_cum, s_cum = -np.inf, hi_hat, 0.0, 0.0
    for k in range(1, rounds + 1):
        ub, lb, yk, ts, ss = C.weighted_saa(pts, w, m)
        lo_k, hi_k, pts, w, _, te, se = C.deev(yk, m, pool=pool)
        RP_lo = max(RP_lo, lb)
        best_hi = min(best_hi, hi_k)
        t_cum += ts + te
        s_cum += ss + se
        row.update({f"y{k}": C.label(yk), f"U{k}": hi_hat - RP_lo, f"L{k}": max(0.0, lo_hat - best_hi),
                    f"Gap{k}": best_hi - RP_lo, f"t{k}": t_cum, f"s{k}": s_cum, f"npts{k}": len(w)})
        print(f"{name} round {k}: y {C.label(yk)} U {row[f'U{k}']:.1f} L {row[f'L{k}']:.1f} "
              f"Gap {row[f'Gap{k}']:.1f} t {t_cum:.1f}s (solver {s_cum:.1f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else float("inf"))
