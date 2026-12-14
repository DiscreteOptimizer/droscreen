# Facility location (Liu, Saldanha-da-Gama, Wang and Mao)

Adapters that apply the tests to the distributionally robust facility location models of

> T. Liu, F. Saldanha-da-Gama, S. Wang, Y. Mao. Robust stochastic facility location: Sensitivity analysis
> and exact solution. *INFORMS Journal on Computing* 34(5) (2022) 2776–2803.
> https://doi.org/10.1287/ijoc.2022.1206

using the authors' code and data, https://github.com/INFORMSJoC/2021.0129 (MIT license), at commit
`028143e`. Their code is not part of this repository; `setup.sh` clones it, and the adapters import the
authors' routines unchanged. Parts of `dds_liu.py` follow the formulation of the authors' separation problem
(`SP_MICP`); the authors' MIT license is reproduced in `LICENSE-upstream`.

## Files

| File | Content |
|---|---|
| `setup.sh` | clones the authors' repository into `upstream/` (or `$LIU_REPO`) and installs the environment of this folder |
| `liu_common.py` | instances, worst-case evaluation of a fixed design and weighted sample average problem, through the authors' routines |
| `screen.py` | the tests on the 26 instances |
| `run_snbd.py` | the authors' exact S-NBD algorithm, unchanged, under the same limit and with per-iteration records |
| `eval_fixed_y.py`, `screen_sec61.py` | the instance of Section 6.1 of the article, with `DRP` by enumeration of all `2^10` designs |
| `dds_liu.py` | upper bound on `DDS` by the restricted master problem |
| `instances.txt` | the 52 runs (tests and S-NBD on 26 instances) |
| `instances_numericfocus.txt` | reruns with `NumericFocus 3` after numerical failures of the default run |
| `instances_sec61.txt` | enumeration and `DDS` bound for Section 6.1 |
| `job.sbatch`, `run_local.sh` | SLURM array job and a local runner |

This folder has its own `pyproject.toml`, since the authors' code requires `numpy<2`.

## Run

Requires Gurobi with a valid license (`GRB_LICENSE_FILE`). From the repository root:

```bash
bash external/liu/setup.sh
# one instance by hand
uv run --project external/liu python external/liu/screen.py ap_I10_J10_K3 3 /tmp/screen.csv 3600
# all runs on a SLURM cluster
mkdir -p logs/liu
INSTANCES=external/liu/instances.txt TAG=main \
    sbatch --array=1-52%30 --time=04:00:00 --mem=16G --export=ALL external/liu/job.sbatch
# or on one machine, two runs at a time
bash external/liu/run_local.sh results/facility_location/rerun
```
