"""KS band: exact worst case against an LP, the dominating law, and the ordered-cost bound
(Proposition "ordered costs" of the paper) on random bands."""
import numpy as np
import pytest
from scipy.optimize import linprog

from droscreen.ks import dominating, worst_case, zeta



def band(est, r):
    n = len(est)
    L = np.tril(np.ones((n - 1, n)))                      # F(j) = sum_{k<=j} p_k, j < n
    G = np.cumsum(est)[:-1]
    return np.vstack([L, -L]), np.concatenate([G + r, r - G])


def lp_worst(c, est, r):
    A, b = band(est, r)
    res = linprog(-c, A_ub=A, b_ub=b, A_eq=np.ones((1, len(c))), b_eq=[1.0], bounds=[(0, None)] * len(c),
                  method="highs")
    return -res.fun


def random_case(rng):
    n = int(rng.integers(3, 40))
    counts = rng.multinomial(int(rng.integers(5, 200)), rng.dirichlet(np.ones(n)))
    return counts / counts.sum(), float(rng.uniform(0.01, 0.6))


@pytest.mark.parametrize("trial", range(60))
def test_worst_case_matches_lp(trial):
    rng = np.random.default_rng(trial)
    est, r = random_case(rng)
    c = rng.normal(size=len(est)) + 0.3 * np.arange(len(est))
    value, law = worst_case(c, est, r)
    assert value == pytest.approx(lp_worst(c, est, r), rel=1e-7, abs=1e-9)
    A, b = band(est, r)
    assert law.min() >= -1e-12 and law.sum() == pytest.approx(1.0)
    assert np.all(A @ law <= b + 1e-9)
    assert law @ c == pytest.approx(value)


@pytest.mark.parametrize("trial", range(200))
def test_dominating_law_and_ordered_cost_bound(trial):
    rng = np.random.default_rng(10_000 + trial)
    est, r = random_case(rng)
    p_bar = dominating(est, r)
    A, b = band(est, r)
    assert np.all(A @ p_bar <= b + 1e-9)                  # p_bar lies in the band
    # nondecreasing costs: E_{p_bar} c is the worst case (Prop. "ordered costs" (i))
    c = np.abs(rng.normal(size=len(est))).cumsum()
    assert worst_case(c, est, r)[0] == pytest.approx(p_bar @ c, rel=1e-9)
    # arbitrary costs: E_{p_bar} c <= worst case <= E_{p_bar} c + 2 zeta(c) (Prop. "ordered costs" (ii))
    c = rng.normal(size=len(est)) + 0.3 * np.arange(len(est))
    wc = worst_case(c, est, r)[0]
    assert p_bar @ c - 1e-9 <= wc <= p_bar @ c + 2 * zeta(c) + 1e-9


def test_zeta():
    assert zeta([1, 2, 3]) == 0.0
    assert zeta([3, 1, 2]) == 1.0


@pytest.mark.parametrize("trial", range(30))
def test_restricted_master_matches_pipeline(trial):
    """droscreen.ks.restricted_master equals the Kelley LP of the test bed pipeline (band from sets.ks_band)."""
    from droscreen.ks import restricted_master
    from droscreen.testbed.drp import KSSample
    from droscreen.testbed.pipeline import kelley_ks

    rng = np.random.default_rng(20_000 + trial)
    n, N = int(rng.integers(3, 30)), int(rng.integers(5, 100))
    est = np.bincount(rng.integers(0, n, size=N), minlength=n) / N
    sample = KSSample(est, N, 0.1)
    Q = rng.normal(size=(int(rng.integers(1, 6)), n)) + 0.2 * np.arange(n)
    tau, p = restricted_master(Q, est, sample.radius)
    tau_pipe, _ = kelley_ks(list(Q), sample.polytope())
    assert tau == pytest.approx(tau_pipe, rel=1e-7, abs=1e-9)
    assert min(Q @ p) == pytest.approx(tau, rel=1e-7, abs=1e-9)
