"""droscreen: tests that decide, from stochastic solves and worst-case evaluations of fixed decisions,
whether a distributionally robust problem needs to be solved.

``droscreen.screen``   bounds and decisions of the tests, a generic test loop, the decomposition
``droscreen.ks``       Kolmogorov--Smirnov band on an ordered finite support: exact worst case,
                       dominating law, and the ordered-cost bound
``droscreen.testbed``  the facility test bed of the paper (needs gurobipy)
"""

from .screen import IMPROVE, OPEN, REPLACE, RETAIN, Round, Split, TestResult, bounds, decide, run_tests, split

__version__ = "1.0.0"

__all__ = ["IMPROVE", "OPEN", "REPLACE", "RETAIN", "Round", "Split", "TestResult", "bounds", "decide",
           "run_tests", "split", "__version__"]
