"""Runs the authors' exact S-NBD algorithm (unchanged) on an instance of liu_common.load under a wall-clock
limit, and records per iteration (parsed from the algorithm's own output: Upper_Bound, Lower_Bound,
Total computation time) the bounds, the solver time (sum of Gurobi runtimes, the authors' measure) and the
wall time. Reports the time until UB - LB <= delta |RP(hat P)| for delta = 1 and 0.1 percent, also when the
limit stops the run (status timelimit; the bounds are then those of the last completed iteration).

Usage: uv run python run_snbd.py <instance> <out.csv> [time limit in s, default 3600]
"""
import contextlib
import csv
import io
import os
import re
import signal
import sys
import tempfile
import time

import numpy as np

import liu_common as C


class TimeLimit(Exception):
    pass


class Recorder(io.TextIOBase):
    """Parses the per-iteration output of S-NBD; records (wall, solver, UB, LB) at each iteration end."""

    def __init__(self, t0, sink):
        self.t0, self.sink, self.buf = t0, sink, ""
        self.ub = self.lb = None
        self.rows = []

    def write(self, s):
        self.sink.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if (mt := re.search(r"Upper_Bound = ([-\d.eE+]+)", line)):
                self.ub = float(mt.group(1))
            elif (mt := re.search(r"Lower_Bound = ([-\d.eE+]+)", line)):
                self.lb = float(mt.group(1))
            elif (mt := re.search(r"Total[ _][Cc]omputation[ _][Tt]ime[: ]\s*([-\d.eE+]+)", line)) and self.ub is not None:
                self.rows.append((time.perf_counter() - self.t0, float(mt.group(1)), self.ub, self.lb))
        return len(s)


def main(name, out, limit=3600.0):
    m = C.load(name)
    FS = m["FS"]
    RP_hat, _, y_hat, _, _ = C.weighted_saa(m["points"], m["weights"], m)
    fn = getattr(FS, f"S_NBD_I{m['I']}_J{m['J']}")
    tmp = tempfile.mkdtemp() + os.sep

    def alarm(*_):
        raise TimeLimit()

    signal.signal(signal.SIGALRM, alarm)
    t0 = time.perf_counter()
    rec = Recorder(t0, open(os.devnull, "w"))
    status, y_R = "optimal", ""
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        with contextlib.redirect_stdout(rec):
            res = fn(m["I"], m["J"], m["K"], 2 * m["J"], m["A"], m["b"], m["Sig"], m["dbar"], m["dp"], m["dm"],
                     m["sigma"], m["c"], m["f"].reshape(-1, 1), m["p"], m["q"], m["r"], tmp)  # f as a column
        y_R = C.label(np.ravel(res[1][:, -1]))
    except TimeLimit:
        status = "timelimit"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    wall = time.perf_counter() - t0
    rows = rec.rows
    if not rows:
        raise RuntimeError("no completed iteration")
    w, s, ub, lb = map(np.array, zip(*rows))
    row = dict(instance=name, status=status, limit=limit, RP_hat=RP_hat, DRP_ub=ub[-1], DRP_lb=lb[-1], y_R=y_R,
               iters=len(rows), solver_time=s[-1], wall_time=wall)
    for tag, d in (("1", 0.01), ("01", 0.001)):
        idx = next((i for i in range(len(rows)) if ub[i] - lb[i] <= d * abs(RP_hat)), None)
        row[f"s_gap{tag}"] = s[idx] if idx is not None else float("inf")
        row[f"w_gap{tag}"] = w[idx] if idx is not None else float("inf")
    new = not os.path.isfile(out)
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    print("ROW", row, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 3600.0)
