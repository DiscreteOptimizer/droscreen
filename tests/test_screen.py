"""Generic tests (droscreen.screen) on random finite problems with a KS band, against brute force:
the bounds of Proposition "fast screen" must enclose the true values, and every decision must agree with
the exact DRP."""
import numpy as np
import pytest

from droscreen import IMPROVE, REPLACE, RETAIN, decide, run_tests, split
from droscreen.ks import worst_case

def problem(rng):
    n, m = int(rng.integers(4, 15)), int(rng.integers(2, 12))
    C = rng.normal(size=(m, n)) + rng.uniform(0, 0.4) * np.arange(n) * rng.normal(size=(m, 1))
    counts = rng.multinomial(int(rng.integers(5, 60)), rng.dirichlet(np.ones(n)))
    return C, counts / counts.sum(), float(rng.uniform(0.02, 0.4))


@pytest.mark.parametrize("trial", range(150))
def test_bounds_and_decisions(trial):
    C, est, r = problem(np.random.default_rng(1000 + trial))
    deev = np.array([worst_case(c, est, r)[0] for c in C])
    DRP = deev.min()
    x_hat = int(np.argmin(C @ est))
    RP_hat = float(C[x_hat] @ est)

    def wc(x):
        return worst_case(C[x], est, r)

    def sto(p):
        x = int(np.argmin(C @ p))
        return x, float(C[x] @ p)

    res = run_tests(x_hat, RP_hat, wc, sto, rounds=3)
    vdrs = deev[x_hat] - DRP
    for rd in res.rounds:
        assert rd.L <= vdrs + 1e-9 <= rd.U + 2e-9            # L <= VDRS(x_hat) <= U
        assert min(res.DEEV[: res.rounds.index(rd) + 1] + [deev[x_hat]]) - DRP <= rd.Gap + 1e-9
    for delta in (0.0, 0.01, 0.1, 0.5):
        kind, _ = decide(res.rounds, delta)
        if kind == RETAIN:
            assert vdrs <= delta + 1e-9
        elif kind == REPLACE:
            assert deev[res.best] - DRP <= delta + 1e-9          # decisions are row indices here
        elif kind == IMPROVE:
            assert vdrs > delta - 1e-9
    s = split(deev[x_hat], RP_hat, DRP, res.DDS_lower)
    assert s.VDRS + s.DVDI + s.DDS_minus_RP == pytest.approx(deev[x_hat] - RP_hat)
    assert s.VDRS == pytest.approx(vdrs) and s.DVDI >= -1e-9 and s.DDS_minus_RP >= -1e-9


def test_decide_order():
    from droscreen import Round
    assert decide([Round(U=5, L=0, Gap=0.5)], 1.0) == (REPLACE, 1)
    assert decide([Round(U=0.5, L=0, Gap=0.5)], 1.0) == (RETAIN, 1)
    assert decide([Round(U=5, L=2, Gap=3), Round(U=4, L=2, Gap=3)], 1.0) == (IMPROVE, 2)
    assert decide([Round(U=5, L=0.5, Gap=3)], 1.0) == ("open", 1)
