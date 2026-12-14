# droscreen

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25191481.svg)](https://doi.org/10.5281/zenodo.25191481)

Screening tests for the value of a distributionally robust solution, and the code, data and results of the
computational study of the article

> K.-M. Aigner, M. Betz, F. Rösel, L. Weidner. *The Value of Information and the Distributionally Robust
> Solution.* Manuscript, 2026.

Given a nominal decision `x_hat` (the stochastic solution at the empirical law `hat P`), the tests decide
from a few stochastic solves under worst-case laws whether `x_hat` can be **retained**, should be
**replaced** by one of the computed candidates, or can be **improved** by a distributionally robust
decision, each with a certificate in terms of a tolerance `delta`. Round `k` gives the bounds

```
U_k   = DEEV(x_hat) - max_j RP^-(p_j)        >= VDRS(x_hat) + DVDI
L_k   = DEEV(x_hat) - min_j DEEV(x_j)        <= VDRS(x_hat)
Gap_k = min_j DEEV(x_j) - max_j RP^-(p_j)    >= VDRS(best candidate) + DVDI
```

where `DEEV(x)` is the worst-case expected cost of a fixed decision, `RP^-(p)` a lower bound on the
optimal value of the stochastic problem under the law `p`, `VDRS(x) = DEEV(x) - DRP` and `DVDI = DRP - DDS`
(Proposition "fast screen" of the article). The decision rule is: retain if `U_k <= delta`, replace if
`Gap_k <= delta`, improve if `L_k > delta` after the last round, otherwise open.

## Contents

| Path | Content |
|---|---|
| `src/droscreen/screen.py` | generic tests: `run_tests`, `bounds`, `decide`, and `split` (decomposition of `DEEV(x_hat) - RP(hat P)`) |
| `src/droscreen/ks.py` | Kolmogorov-Smirnov band: exact worst case in `O(n log n)`, dominating law, ordered-cost bound, restricted master problem |
| `src/droscreen/testbed/` | facility location test bed of the article (instances, samples, models, pipeline) |
| `external/azema/` | adapters for the unit commitment code of Azéma, Leclère and van Ackooij (Julia) |
| `external/liu/` | adapters for the facility location code of Liu, Saldanha-da-Gama, Wang and Mao (Python) |
| `results/` | raw results of all runs of the article, one CSV per run (columns in `results/README.md`) |
| `scripts/` | evaluation: decisions, decomposition and timing tables, figures |
| `jobs/` | instance list and SLURM and local runners for the test bed |
| `examples/` | a quickstart with the generic interface and the capacity example of Section 2 of the article |
| `tests/` | unit tests (pytest) |

## Installation

Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DiscreteOptimizer/droscreen.git
cd droscreen
uv sync --extra highs --extra test         # core, HiGHS backend, tests
uv sync --all-extras                       # additionally gurobipy 13.0.3 and matplotlib
```

The core (`droscreen`, `droscreen.ks`) needs only numpy and scipy. The test bed solves its models with
Gurobi (`DROSCREEN_BACKEND=gurobi`, default) or HiGHS (`DROSCREEN_BACKEND=highs`); the reference robust
solve and all runs of the article use Gurobi, which needs a license (free for academic use).

## Quickstart

```python
import droscreen

# stochastic(p) -> (decision, lower bound on RP(p)); worst_case(x) -> (DEEV(x), worst-case law)
result = droscreen.run_tests(x_hat, RP_hat, worst_case=worst_case, stochastic=stochastic, rounds=3)
kind, k = result.decide(0.01 * abs(RP_hat))     # "retain", "replace", "improve" or "open"
```

`examples/quickstart.py` runs this on a small capacity problem with a KS band and checks the result against
the exact robust solution:

```bash
uv run python examples/quickstart.py
uv run python examples/capacity_example.py     # the example of Section 2, compared with the paper values
uv run pytest                                  # unit tests and a test bed regression test (HiGHS)
```

## Reproducing the computational study

**Tables and figures from the stored results** (seconds, no solver needed):

```bash
uv run python scripts/decisions.py                  # decisions of all groups, checked against the reference solves
uv run python scripts/decomposition.py              # decomposition table
uv run --extra analysis python scripts/timing.py    # shifted geometric means, run-time ratios, figures/
```

**Rerunning the experiments.** All runs of the article used one core and one Gurobi thread per run on
nodes with two Intel Xeon Gold 6326 processors (2.9 GHz) and 256 GB of memory under AlmaLinux 8.10. Values
and decisions do not depend on the machine (up to solver tolerances); times do.

| Group | Software | Command |
|---|---|---|
| Test bed, 320 runs | Python, Gurobi 13.0.3 | `MODE=main sbatch --array=1-320 jobs/testbed.sbatch` (also `MODE=round0`, `MODE=ordered`), or `bash jobs/run_testbed_local.sh main <outdir>` |
| Unit commitment, 2 x 162 runs | Julia 1.11.5, Gurobi 12.0.2 | see `external/azema/README.md` (also on small differences to the stored runs) |
| Facility location, 26 instances | Python, Gurobi 13.0.3 | see `external/liu/README.md` |

A single test bed run:

```bash
uv run --extra gurobi python -m droscreen.testbed.pipeline T3 medium 2 20 0.5 out.csv --support-size 250
```

Each run limits the reference robust solve to 3600 s. The test bed instances and samples are generated
from fixed seeds (`droscreen.testbed.generators`), so a rerun reproduces them exactly.

## Third-party code

The adapters in `external/` call the code of the authors of the two applications, which is not part of
this repository and is downloaded by the setup scripts at the commits used in the article:

* https://github.com/MathisAzema/PSCC-SUC, commit `87d2f17` (M. Azéma, V. Leclère, W. van Ackooij,
  *Electric Power Systems Research* 263 (2027) 113754, https://doi.org/10.1016/j.epsr.2026.113754);
* https://github.com/INFORMSJoC/2021.0129, commit `028143e`, MIT license (T. Liu, F. Saldanha-da-Gama,
  S. Wang, Y. Mao, *INFORMS Journal on Computing* 34(5) (2022) 2776–2803,
  https://doi.org/10.1287/ijoc.2022.1206).

## Citation

Please cite the article and this software. Version 1.0.0, the version used in the article, is archived on
Zenodo:

> M. Betz, F. Rösel. *droscreen: screening tests for the value of a distributionally robust solution*,
> version 1.0.0. Zenodo, 2026. https://doi.org/10.5281/zenodo.25191481

The DOI https://doi.org/10.5281/zenodo.25191480 always points to the latest version. `CITATION.cff` holds
the software metadata.

## License

MIT, see `LICENSE`.
