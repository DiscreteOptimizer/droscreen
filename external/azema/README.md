# Unit commitment (Azéma, Leclère and van Ackooij)

Adapters that apply the tests to the two-stage unit commitment models of

> M. Azéma, V. Leclère, W. van Ackooij. Distributionally robust unit commitment models: Theory and
> numerical results. *Electric Power Systems Research* 263 (2027) 113754.
> https://doi.org/10.1016/j.epsr.2026.113754

using the authors' Julia code, https://github.com/MathisAzema/PSCC-SUC, at commit `87d2f17`. Their code
is not part of this repository; `setup.sh` clones it. All solves (nominal, reweighted stochastic solves,
reference robust solve) run through the authors' Benders implementation; `screen_uc.jl` only builds the
reweighted master problems and computes worst cases and bounds.

**Deviation from the authors' code.** The KL master problem of the authors declares the auxiliary
variable `thermal_fuel_cost_KL[s] >= 0`. This truncates the dual term at zero and overstates the KL worst
case. The reference KL solve here (`master_KL_exact` in `screen_uc.jl`) uses the same master with that
variable free; everything else is the authors' code.

## Files

| File | Content |
|---|---|
| `setup.sh` | installs Julia 1.11.5 (checksum checked), clones the authors' code, instantiates its environment (Gurobi.jl, Gurobi 12.0.2 as fixed in their manifest) |
| `env.sh` | paths; every variable can be set before sourcing |
| `screen_uc.jl` | the tests, the reference robust solve and the bounds on `DDS` |
| `verify_dds_bounds.jl` | checks of the worst-case and restricted-master routines for KL and AVaR |
| `instances_ieee118.txt` | the 162 runs on IEEE 118 (KL with two error scalings, AVaR) |
| `instances_6bus.txt` | the 162 runs on the 6-bus system with the `DDS` post-analysis |
| `job.sbatch` | SLURM array job, one line of an instance list per task |

A line of an instance list reads
`<system> <set> <rho> <S> <batch> <time limit per solve> <error scale> <rule> <rounds> <polish> [<DDS iterations> <MIP gap in percent>]`.

## Run

Requires Gurobi with a valid license (`GRB_LICENSE_FILE`), git and curl. From the repository root:

```bash
bash external/azema/setup.sh
. external/azema/env.sh
# checks of the bound routines
(cd "$AZ_REPO" && "$JULIA" --project=. ../verify_dds_bounds.jl)
# one run by hand (6-bus, AVaR, rho 0.7, S = 10, batch 1)
(cd "$AZ_REPO" && "$JULIA" --project=. ../screen_uc.jl 6bus AVAR 0.7 10 1 3600 /tmp/out.csv 1.0 kelley 3 fix 30)
# all runs on a SLURM cluster
mkdir -p logs/uc
INSTANCES=external/azema/instances_ieee118.txt TAG=ieee118 \
    sbatch --array=1-162%64 --time=12:00:00 --mem=16G --export=ALL external/azema/job.sbatch
INSTANCES=external/azema/instances_6bus.txt TAG=6bus \
    sbatch --array=1-162%64 --time=12:00:00 --mem=8G --export=ALL external/azema/job.sbatch
```

The paths `../screen_uc.jl` assume the default `AZ_REPO=external/azema/upstream`. Each run must start in
the authors' repository root, since their parser reads `Data/` relative to it.
