"""Regression test of the facility test bed against the runs of the paper (results/testbed/main), without
Gurobi: instances and samples are regenerated from their seeds, the nominal stochastic problem is solved with
HiGHS (LP for class T1), and RP(hat P) and DEEV(x_hat) must match the stored values."""
import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("highspy")

ROW = Path(__file__).resolve().parents[1] / "results" / "testbed" / "main" / "T1_medium_1_20_0_M250_full.csv"


def test_nominal_solve_reproduces_paper_run(monkeypatch):
    monkeypatch.setenv("DROSCREEN_BACKEND", "highs")
    from droscreen.ks import worst_case
    from droscreen.testbed import problems
    from droscreen.testbed.pipeline import instance_and_sample

    with open(ROW) as fh:
        ref = next(csv.DictReader(fh))
    inst, sample = instance_and_sample("T1", "medium", 1, 20, 0.0, support_size=250)
    assert inst.scenarios == 250 and sample.size == 20
    sol, u = problems.stochastic(inst, sample.estimate, time_limit=600.0, gap=1e-4)
    assert sol.objective == pytest.approx(float(ref["RP_hat"]), rel=1e-6)
    deev, law = worst_case(problems.costs(inst, np.asarray(u, float)), sample.estimate, sample.radius)
    assert deev == pytest.approx(float(ref["DEEV_hat"]), rel=1e-6)
