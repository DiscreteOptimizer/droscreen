# Results of the computational study

One CSV file per run, one row per file (header in the first line). These are the raw results behind the
tables and figures of the section "Computational Study" of the article; `scripts/` turns them into the
numbers of the paper. Notation follows the paper: `x_hat` is the nominal decision (stochastic solve at the
empirical law hat P), `RP(p)` the optimal value of the stochastic problem under the law `p`, `DEEV(x)` the
worst-case expected cost of a fixed decision `x` over the ambiguity set, `DRP` the optimal value of the
distributionally robust problem, `DDS = sup_p RP(p)`, `VDRS(x_hat) = DEEV(x_hat) - DRP` and
`DVDI = DRP - DDS`. `U_k`, `L_k`, `Gap_k` are the bounds of Proposition "fast screen" after round `k`.
All times are wall-clock seconds on one core with one solver thread.

| Folder | Runs | Producer |
|---|---|---|
| `testbed/main` | 320 | `python -m droscreen.testbed.pipeline ... --support-size 250` |
| `testbed/round0` | 320 | the same with `--round0` (the paper uses these rows for `h = 0`) |
| `testbed/ordered` | 320 | `python -m droscreen.testbed.ordered ... 250` |
| `unit_commitment/ieee118` | 162 | `external/azema/screen_uc.jl`, list `external/azema/instances_ieee118.txt` |
| `unit_commitment/6bus` | 162 | `external/azema/screen_uc.jl`, list `external/azema/instances_6bus.txt` |
| `facility_location/main` | 26 instances | `external/liu/screen.py` and `external/liu/run_snbd.py` |
| `facility_location/sec61` | 1 instance | `external/liu/screen_sec61.py` (enumeration) and `external/liu/dds_liu.py` |

## Test bed (`testbed/main`, `testbed/round0`)

File name `<class>_<size>_<path>_<N>_<h_rel>_M250_full.csv`.

| Column | Meaning |
|---|---|
| `template`, `size`, `path`, `N`, `h_rel` | instance class T1 to T4, network size, sample path (seed), sample size, holding cost relative to the mean unit capacity cost |
| `holding`, `sites`, `customers` | absolute holding cost, number of sites and customers |
| `support_size`, `support`, `scenarios` | number `M` of support points of the true law, support mode, number of scenarios in the model |
| `RP_hat`, `RP_hat_lb` | `RP(hat P)` (incumbent) and its lower bound (MIP dual bound) |
| `DEEV_hat` | `DEEV(x_hat)`, exact KS worst case |
| `t_saa`, `t_eval` | time of the nominal solve and of the evaluation of `x_hat` |
| `round0`, `RP_bar_lb`, `E_bar`, `zeta`, `DEEV_bar`, `upper_zeta`, `Gap0`, `t_r0` | `round0` only: round under the dominating law `p_bar`; lower bound on `RP(p_bar)`, `E_{p_bar} c(x_bar)`, `zeta(c(x_bar))`, `DEEV(x_bar)`, the bound `E_{p_bar} c + 2 zeta`, `Gap0 = DEEV(x_bar) - RP^-(p_bar)`, time |
| `U{k}`, `L{k}`, `Gap{k}`, `t{k}` | bounds after round `k = 1, 2, 3` and the cumulative test time after the nominal solve |
| `DRP_ub`, `DRP_lb`, `DEEV_xR` | reference robust solve: upper and lower bound on `DRP`, `DEEV` of its decision |
| `dro_status`, `t_dro` | status and time of the robust solve (limit 3600 s) |
| `t_dro_gap1`, `t_dro_gap01` | time at which incumbent minus bound of the robust solve first reached 1 and 0.1 percent of `\|RP(hat P)\|` (`inf` or `Inf` if never) |
| `VDRS_hat_lo`, `VDRS_hat_hi` | bounds on `VDRS(x_hat)` from the robust solve |
| `DDS_lo`, `DDS_hi`, `DVDI_lo`, `DVDI_hi`, `n_dds`, `t_dds` | post-analysis: bounds on `DDS` and `DVDI`, iterations and time of the restricted master |

## Test bed, ordered-cost test alone (`testbed/ordered`)

| Column | Meaning |
|---|---|
| `radius` | radius of the KS band |
| `RP_bar`, `RP_bar_lb` | `RP(p_bar)` and its lower bound |
| `E_bar`, `zeta`, `DEEV_bar`, `upper_zeta` | as in `round0` |
| `tv_pbar_wc` | total variation distance between `p_bar` and the worst-case law of `x_bar` |
| `t_pbar`, `t_sto`, `t_costs`, `t_deev` | times of `p_bar`, of the stochastic solve, of the scenario costs and of `DEEV(x_bar)` |

## Unit commitment (`unit_commitment/ieee118`, `unit_commitment/6bus`)

File name `<system>_<set>_<rho>_<S>_<batch>_f<scale>_<rule>_k<rounds>_<polish>[_dds<iters>_gap<gap>].csv`.

| Column | Meaning |
|---|---|
| `system`, `S`, `batch`, `set`, `rho`, `force` | test system, number of wind scenarios, scenario batch, ambiguity set (KL or AVaR), its parameter, scaling of the wind forecast errors in the authors' code |
| `rule`, `polish` | rule for the next law (`alt`: worst law of the newest candidate, `kelley`: restricted master) and the optional fourth round with the commitment of `x_hat` fixed (`fix`) |
| `RP_hat_ub`, `RP_hat_lb` | upper and lower bound on `RP(hat P)` from the authors' Benders code (MIP gap 0.1 percent); the paper scales `delta` with `RP_hat_ub` |
| `DEEV_hat`, `DRP_ub`, `DRP_lb`, `DEEV_xR`, `VDRS_hat_lo`, `VDRS_hat_hi` | as for the test bed |
| `same_xR_hat` | 1 if the robust and the nominal commitment coincide |
| `t_saa`, `t_eval`, `t_dro`, `t_dro_gap1`, `t_dro_gap01` | as for the test bed |
| `U{k}`, `L{k}`, `Gap{k}`, `t{k}` | bounds after round `k = 1, ..., 4` (round 4 is the `fix` round) |
| `DDS_lo`, `DDS_hi`, `DVDI_lo`, `DVDI_hi`, `n_dds`, `t_dds` | 6-bus only: post-analysis as for the test bed |

## Facility location (`facility_location/main`)

`screen_<instance>.csv` from `external/liu/screen.py`; `snbd_<instance>.csv` from the authors' exact
S-NBD algorithm under the same protocol. Files with the suffix `_NumericFocus3` are reruns with the
Gurobi parameter `NumericFocus 3` after numerical failures of the default run; they replace the default
run of the same instance (`scripts/data.py`).

| Column (`screen_*`) | Meaning |
|---|---|
| `instance`, `I`, `J`, `K` | instance name, number of sites, customers and states |
| `status`, `limit` | `done` or `timelimit`, overall wall-clock limit |
| `y_hat`, `y{k}` | open sites (1-based, `_`-separated) of `x_hat` and of the candidate of round `k` |
| `RP_hat`, `RP_hat_lb` | `RP(hat P)` and its lower bound |
| `DEEV_hat_lo`, `DEEV_hat_hi` | bounds on `DEEV(x_hat)` from the authors' constraint generation with the design fixed |
| `t_*`, `s_*` | wall-clock time and sum of Gurobi runtimes (the measure of the authors' published times) |
| `it_eval`, `npts{k}` | iterations of the evaluation, support points of the worst law of round `k` |
| `U{k}`, `L{k}`, `Gap{k}` | bounds after round `k` |
| `S_NBD_*`, `BD_*` | published results of the authors' S-NBD and BD runs (bounds, time, time to 1 and 0.1 percent gap) |

| Column (`snbd_*`) | Meaning |
|---|---|
| `status`, `limit` | `optimal` or `timelimit`, time limit |
| `RP_hat`, `DRP_ub`, `DRP_lb`, `y_R` | `RP(hat P)`, bounds on `DRP` and the design of the S-NBD run |
| `iters`, `solver_time`, `wall_time` | S-NBD iterations, sum of Gurobi runtimes, wall clock |
| `s_gap1`, `w_gap1`, `s_gap01`, `w_gap01` | solver and wall-clock time to an absolute gap of 1 and 0.1 percent of `RP(hat P)` |

`facility_location/sec61`: `enum_sec61_K1.csv` holds the tests on the instance of Section 6.1 of Liu et
al. together with `DRP` by enumeration of all `2^10` designs (`DRP_hi`, `DRP_lo`, `y_R`, the second best
value `second_hi`); `dds_sec61_K1.csv` and `.log` hold the upper bound on `DDS` by the restricted master.
