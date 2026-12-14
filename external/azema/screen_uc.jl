# Screening tests of the paper applied to the unit commitment models of
# Azéma, Leclère, van Ackooij (2027), EPSR 263, 113754 (code: github.com/MathisAzema/PSCC-SUC).
#
# Ambiguity sets handled here reweight the S empirical scenarios (finite support):
#   KL   : {p : KL(p || uniform) <= r},  r = chi2_1 quantile(1-2ρ)/(2S)   (their compute_radius_KL)
#   AVAR : {p : 0 <= p_s <= 1/((1-ρ)S), sum p = 1}                       (their master_AVAR_problem)
#
# For a ambiguity set P with nominal law \hat P (uniform weights) the script computes
#   x_hat      nominal (SAA) decision, solved with the authors' Benders code (UC.risk_neutral)
#   DEEV(x)    worst-case expected cost of a fixed first stage, from S recourse LPs
#   p1         a worst-case law of x_hat
#   x1, RP(p1) stochastic solve at p1 (authors' Benders code, reweighted master and cuts)
# and the bounds of Proposition fast-screen:
#   U    = DEEV(x_hat) - LB[RP(p1)]   >= VDRS(x_hat) + DVDI
#   L    = DEEV(x_hat) - DEEV(x1)     <= VDRS(x_hat)
#   Gap1 = DEEV(x1)    - LB[RP(p1)]   >= VDRS(x1) + DVDI   (x1 is Gap1-optimal for the DRO problem)
# The reference is the authors' full DRO solve (UC.AVAR; for KL the corrected master KL_exact below).
#
# Usage (from the authors' repository root, so that their parser finds Data/):
#   julia --project=. <this file> <system> <set> <rhos> <Ss> <batches> <timelimit> <outcsv>
#       [force] [rule] [iters] [polish] [dds_iters]
#   system in {6bus, 118}; set in {KL, AVAR}; rhos, Ss, batches comma-separated lists
#
# Optional arguments: force (wind error scaling of the authors' code, default 1.0) and the rule that
# picks the next law p_{k+1}:
#   alt    : p_{k+1} = worst law of the newest candidate x_k (alternating scheme)
#   kelley : p_{k+1} maximizes min_j sum_s p_s Q_j(s) over the set, Q_j = scenario costs of all
#            candidates x_hat, x_1, ..., x_k so far (Kelley cutting planes for DDS = max_p RP(p),
#            since RP is concave in p with supergradient Q(x_p, .)); AVAR only (an LP)
# and the optional last step `fix`: the DRO problem with the commitment (is_on, start_up, start_down)
# fixed to that of x_hat, solved with the same Benders code. Its solution x_fix is one more candidate,
# reported as round iters+1 (U unchanged, L and Gap with x_fix included).

using UC, JuMP, Gurobi, Statistics, Printf, Distributions

const GAP = parse(Float64, get(ENV, "AZ_GAP", "0.1"))   # in percent; authors' default 0.1, i.e. MIPGap 0.1 percent

# ---------------------------------------------------------------- evaluation of a fixed first stage
"""
    scenario_costs(inst, fs, S, batch; force=1.0) -> Vector{Float64}

Total cost (fixed + first-stage dispatch + recourse) of first stage `fs` in each of the S
training scenarios, from the primal model of the authors' out-of-sample evaluation.
"""
function scenario_costs(inst, fs, S, batch; force=1.0)
    T = inst.TimeHorizon
    names = keys(inst.Thermalunits)
    units = inst.Thermalunits
    model = UC.initializeJuMPModel()
    set_silent(model)
    @variable(model, is_on[u in names, t in 0:T], Bin)
    JuMP.fix.(is_on, fs.is_on; force=true)
    @variable(model, start_up[u in names, t in 1:T], Bin)
    JuMP.fix.(start_up, fs.start_up; force=true)
    @variable(model, start_down[u in names, t in 1:T], Bin)
    JuMP.fix.(start_down, fs.start_down; force=true)
    @variable(model, thermal_fuel_cost >= 0)
    @variable(model, thermal_fixed_cost >= 0)
    @variable(model, thermal_cost >= 0)
    Buses = 1:size(inst.Next)[1]
    @variable(model, power_shedding[b in Buses, t in 0:T] >= 0)
    @variable(model, power_curtailement[b in Buses, t in 0:T] >= 0)
    UC.thermal_unit_commit_constraints(model, inst)
    @constraint(model, thermal_cost >= thermal_fuel_cost)
    Lines = inst.Lines
    @variable(model, θ[b in Buses, t in 1:T])
    @variable(model, flow[l in 1:length(Lines), t in 1:T])
    @constraint(model, [l in Lines, t in 1:T], flow[l.id, t] <= l.Fmax)
    @constraint(model, [l in Lines, t in 1:T], flow[l.id, t] >= -l.Fmax)
    @constraint(model, [l in Lines, t in 1:T], flow[l.id, t] == l.B12 * (θ[l.b1, t] - θ[l.b2, t]))
    @variable(model, power[u in names, t in 0:T] >= 0)
    @constraint(model, [i in 1:inst.N1, t in 1:T], power[i, t] == fs.power_ref[i, t+1])
    @constraint(model, [u in units; u.InitialPower != nothing], power[u.name, 0] == u.InitialPower)
    @constraint(model, [u in units, t in 0:T], power[u.name, t] >= u.MinPower * is_on[u.name, t])
    @constraint(model, [u in units, t in 0:T], power[u.name, t] <= u.MaxPower * is_on[u.name, t])
    @variable(model, ξ[b in Buses, t in 1:T])
    @constraint(model, thermal_fuel_cost >= sum(u.LinearTerm * power[u.name, t] for u in units for t in 1:T) +
        sum(UC.SHEDDING_COST * power_shedding[b, t] + UC.CURTAILEMENT_COST * power_curtailement[b, t] for b in Buses for t in 1:T))
    @constraint(model, [t in 1:T, b in Buses],
        sum(power[u.name, t] for u in units if u.Bus == b) + power_shedding[b, t] - power_curtailement[b, t] +
        sum(flow[l.id, t] for l in Lines if l.b2 == b) - sum(flow[l.id, t] for l in Lines if l.b1 == b) ==
        inst.Demandbus[b][t] - force * ξ[b, t])
    @objective(model, Min, thermal_fixed_cost + thermal_cost)

    u0 = inst.uncertainty
    scen = inst.Training_set[batch][1:S]
    costs = zeros(S)
    for (k, s) in enumerate(scen)
        for b in Buses, t in 1:T
            JuMP.fix(ξ[b, t], 0.0)
        end
        for (j, b) in enumerate(inst.BusWind), t in 1:T
            JuMP.fix(ξ[b, t], u0.dev[t] * u0.forecast[j][t] * u0.error[j][t, s])
        end
        optimize!(model)
        termination_status(model) == MOI.OPTIMAL || error("recourse LP not optimal in scenario $s")
        costs[k] = objective_value(model)
    end
    return costs
end

# ---------------------------------------------------------------- worst-case laws on the S scenarios
function kl_worst(Q, r)
    S = length(Q)
    Qmax = maximum(Q)
    spread = Qmax - minimum(Q)
    spread <= 1e-12 * max(1.0, abs(Qmax)) && return mean(Q), fill(1 / S, S)
    if r >= log(S) - 1e-12           # ball contains the point mass on a maximizer
        p = zeros(S); p[argmax(Q)] = 1.0
        return Qmax, p
    end
    weights(α) = (w = exp.((Q .- Qmax) ./ α); w ./ sum(w))
    kl(p) = sum(pi > 0 ? pi * log(pi * S) : 0.0 for pi in p)
    lo, hi = log(spread) - 40.0, log(spread) + 40.0    # in log α; KL decreasing in α
    for _ in 1:200
        mid = (lo + hi) / 2
        if kl(weights(exp(mid))) > r
            lo = mid
        else
            hi = mid
        end
    end
    p = weights(exp(hi))                                   # feasible side: KL <= r
    return sum(p .* Q), p
end

function avar_worst(Q, ρ)
    S = length(Q)
    cap = 1 / ((1 - ρ) * S)
    p = zeros(S)
    left = 1.0
    for s in sortperm(Q; rev=true)
        p[s] = min(cap, left)
        left -= p[s]
        left <= 1e-15 && break
    end
    return sum(p .* Q), p
end

"""
    kelley_avar(Qs, ρ) -> (τ, p)

Law p in the AVAR set {0 <= p_s <= 1/((1-ρ)S), sum p = 1} that maximizes min_j sum_s p_s Qs[j][s],
and the maximum τ. τ >= DDS whenever the Qs are scenario costs of feasible decisions.
"""
function kelley_avar(Qs, ρ)
    S = length(Qs[1])
    m = UC.initializeJuMPModel()
    set_silent(m)
    @variable(m, 0 <= p[1:S] <= 1 / ((1 - ρ) * S))
    @variable(m, τ)
    @constraint(m, sum(p) == 1)
    @constraint(m, [j in eachindex(Qs)], τ <= sum(p[s] * Qs[j][s] for s in 1:S))
    @objective(m, Max, τ)
    optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("Kelley LP not optimal")
    return objective_value(m), max.(value.(p), 0.0) ./ sum(max.(value.(p), 0.0))
end

"""
    kl_ub(Q, r) -> upper bound on sup{p'Q : KL(p || uniform) <= r}

Dual bound α r + α log(mean(exp(Q/α))), valid for every α > 0, at the α of the bisection in kl_worst.
"""
function kl_ub(Q, r)
    S = length(Q)
    Qmax = maximum(Q)
    spread = Qmax - minimum(Q)
    spread <= 1e-12 * max(1.0, abs(Qmax)) && return mean(Q)
    r >= log(S) - 1e-12 && return Qmax
    weights(α) = (w = exp.((Q .- Qmax) ./ α); w ./ sum(w))
    kl(p) = sum(pi > 0 ? pi * log(pi * S) : 0.0 for pi in p)
    lo, hi = log(spread) - 40.0, log(spread) + 40.0
    for _ in 1:200
        mid = (lo + hi) / 2
        kl(weights(exp(mid))) > r ? (lo = mid) : (hi = mid)
    end
    dual(α) = α * r + Qmax + α * log(mean(exp.((Q .- Qmax) ./ α)))
    return min(dual(exp(lo)), dual(exp(hi)), Qmax)
end

"""
    kelley_kl(Qs, r; iters=300) -> (τ, p)

Upper bound τ >= max_{KL(p||u) <= r} min_j p'Qs[j] = min over mixtures λ of sup_p p'(sum_j λ_j Qs[j])
(minimax; every λ gives a valid bound), minimized over λ by Frank-Wolfe, and the worst law p of the
best mixture.
"""
function kelley_kl(Qs, r; iters=100)
    J = length(Qs)
    φ(λ) = kl_ub(sum(λ[j] .* Qs[j] for j in 1:J), r)
    vert = [φ([i == j ? 1.0 : 0.0 for i in 1:J]) for j in 1:J]
    λ = [i == argmin(vert) ? 1.0 : 0.0 for i in 1:J]       # start at the best vertex
    bestτ = minimum(vert)
    for it in 1:iters
        Qbar = sum(λ[j] .* Qs[j] for j in 1:J)
        _, p = kl_worst(Qbar, r)
        g = [sum(p .* Qs[j]) for j in 1:J]                 # supergradient of the sup in λ (Danskin)
        d = [i == argmin(g) ? 1.0 : 0.0 for i in 1:J] .- λ
        sum(g .* d) >= -1e-9 * abs(bestτ) && break          # Frank-Wolfe gap closed
        lo, hi = 0.0, 1.0                                   # golden section on the convex φ(λ + γ d)
        for _ in 1:40
            m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            φ(λ .+ m1 .* d) <= φ(λ .+ m2 .* d) ? (hi = m2) : (lo = m1)
        end
        λ = λ .+ ((lo + hi) / 2) .* d
        bestτ = min(bestτ, φ(λ))
    end
    _, p = kl_worst(sum(λ[j] .* Qs[j] for j in 1:J), r)
    return bestτ, p
end

dds_master(set, Qs, S, ρ) = set == "KL" ? kelley_kl(Qs, UC.compute_radius_KL(S, ρ)) : kelley_avar(Qs, ρ)

worst(set, Q, S, ρ) = set == "KL" ? kl_worst(Q, UC.compute_radius_KL(S, ρ)) : avar_worst(Q, ρ)

# ---------------------------------------------------------------- reweighted stochastic solve with the authors' Benders code
function weighted_options(p)
    S = length(p)
    master = function (instance; silent=true, ρ=0, S::Int64)
        m = UC.initialize_master_problem(instance; silent=silent, S=S)
        T = instance.TimeHorizon
        @constraint(m, m[:thermal_cost] >= sum(p[s] * m[:thermal_fuel_cost][s, t] for t in 1:T for s in 1:S))
        @constraint(m, m[:obj] >= m[:thermal_fixed_cost] + m[:thermal_cost] + m[:dispatch_first_stage])
        return m
    end
    add_cut = function (cb_data, options, master_pb, oracle_pb, instance, Time_subproblem, solution_x; force, S, batch=1, gap, ρ=0.0)
        T = instance.TimeHorizon
        N2 = instance.N - instance.N1
        thermal_cost_val = callback_value(cb_data, master_pb[:thermal_cost])
        fixed_val = callback_value(cb_data, master_pb[:thermal_fixed_cost])
        disp_val = callback_value(cb_data, master_pb[:dispatch_first_stage])
        prod_val = callback_value.(cb_data, master_pb[:prod_tot_first_stage])
        Pmin, Pmax = UC.get_limit_power_solution(instance, solution_x)
        @objective(oracle_pb, Max, sum(oracle_pb[:μₘᵢₙ][i, t] * Pmin[i, t] - oracle_pb[:μₘₐₓ][i, t] * Pmax[i, t] for i in 1:N2 for t in 1:T) +
                                   sum(oracle_pb[:network_cost][t] for t in 1:T))
        cp = [options.second_stage(instance, options, oracle_pb, prod_val, Pmin, Pmax; batch=batch, scenario=s, force=force) for s in 1:S]
        push!(Time_subproblem, [cp[s].computation_time for s in 1:S])
        rec = sum(p[s] * sum(cp[s].objective_value) for s in 1:S)
        if fixed_val + disp_val + rec >= (1 + 0.01 * gap / 100) * (fixed_val + disp_val + thermal_cost_val)
            options._add_optimality_cuts(cb_data, master_pb, instance, cp; S=S)
        end
        return fixed_val + disp_val + rec, [cp[s].objective_value for s in 1:S]
    end
    getvals = function (instance, master_pb, S, cb_data, on, up, down, tcs)
        v = UC.get_value_variables_SP(instance, master_pb, S, cb_data, on, up, down, tcs)
        N, T = instance.N, instance.TimeHorizon
        idx = N * (T + 1) + 2 * N * T + 2          # position of thermal_cost in get_variables_SP
        v[idx] = sum(p[s] * sum(tcs[s]) for s in 1:S)
        return v
    end
    rn = UC.risk_neutral
    return UC.Options("weighted_SP", master, rn.oracle_problem, rn.second_stage, add_cut, rn._add_optimality_cuts,
                      rn.get_variables, getvals, rn.compute_uncertainty, rn.results_second_stage, rn.compute_radius)
end

# ---------------------------------------------------------------- reference KL solve without the sign restriction
# The authors' master_KL_problem declares thermal_fuel_cost_KL[s] >= 0, which truncates the dual term
# alpha*(exp((Z_s-beta)/alpha)-1) at zero and overstates the KL worst case. The reference solve below uses
# the same master with that variable free. Everything else (cuts, radius, Benders loop) is the authors' code.
function master_KL_exact(instance; silent=true, ρ=0, S::Int64)
    model = UC.initialize_master_problem(instance; silent=silent, S=S)
    T = instance.TimeHorizon
    @variable(model, thermal_fuel_cost_KL[s in 1:S])
    @constraint(model, model[:thermal_cost] >= sum(thermal_fuel_cost_KL[s] for s in 1:S) / S)
    @variable(model, α >= 0)
    @variable(model, β)
    UC.thermal_unit_commit_constraints(model, instance)
    @constraint(model, [s in 1:S], thermal_fuel_cost_KL[s] >= sum(model[:thermal_fuel_cost][s, t] for t in 1:T) - β)
    @constraint(model, model[:obj] >= model[:thermal_fixed_cost] + model[:dispatch_first_stage] + model[:thermal_cost] + β + α * ρ)
    return model
end
const KL_exact = let k = UC.KL
    UC.Options("KL", master_KL_exact, k.oracle_problem, k.second_stage, k.add_cut, k._add_optimality_cuts,
               k.get_variables, k.get_value_variables, k.compute_uncertainty, k.results_second_stage, k.compute_radius)
end

# ---------------------------------------------------------------- DRO solve with fixed commitment
"""
    fixed_commitment(opts, fs) -> Options

The options `opts` with a master problem whose commitment variables are fixed to those of `fs`.
"""
function fixed_commitment(opts, fs)
    master = function (instance; kw...)
        m = opts.master_problem(instance; kw...)
        JuMP.fix.(m[:is_on], fs.is_on; force=true)
        JuMP.fix.(m[:start_up], fs.start_up; force=true)
        JuMP.fix.(m[:start_down], fs.start_down; force=true)
        return m
    end
    return UC.Options(opts.name, master, opts.oracle_problem, opts.second_stage, opts.add_cut, opts._add_optimality_cuts,
                      opts.get_variables, opts.get_value_variables, opts.compute_uncertainty, opts.results_second_stage,
                      opts.compute_radius)
end

# ---------------------------------------------------------------- Gurobi log of the DRO master
"""
    logged(opts, path) -> Options

The options `opts` with a master problem that writes the Gurobi log to `path` (no console output,
one log line per second). Used to read off when the DRO solve first reaches a given gap.
"""
function logged(opts, path)
    master = function (instance; kw...)
        m = opts.master_problem(instance; kw...)
        MOI.set(m, MOI.Silent(), false)
        set_optimizer_attribute(m, "LogToConsole", 0)
        set_optimizer_attribute(m, "LogFile", path)
        set_optimizer_attribute(m, "DisplayInterval", 1)
        return m
    end
    return UC.Options(opts.name, master, opts.oracle_problem, opts.second_stage, opts.add_cut, opts._add_optimality_cuts,
                      opts.get_variables, opts.get_value_variables, opts.compute_uncertainty, opts.results_second_stage,
                      opts.compute_radius)
end

"""
    time_to_gap(path, absgaps) -> Vector{Float64}

From a Gurobi MIP log: for each absolute gap g, the first time (s) at which incumbent - best bound <= g
(Inf if never). Node lines end with `<incumbent> <bestbd> <gap>% <it/node> <time>s`.
"""
function time_to_gap(path, absgaps)
    res = fill(Inf, length(absgaps))
    isfile(path) || return res
    for line in eachline(path)
        tok = split(strip(line))
        length(tok) >= 5 || continue
        endswith(tok[end], "s") || continue
        i = findlast(t -> endswith(t, "%"), tok)
        (i === nothing || i < 3) && continue
        t = tryparse(Float64, chop(tok[end]))
        inc = tryparse(Float64, tok[i-2]); bd = tryparse(Float64, tok[i-1])
        (t === nothing || inc === nothing || bd === nothing) && continue
        for (k, g) in enumerate(absgaps)
            isinf(res[k]) && inc - bd <= g && (res[k] = t)
        end
    end
    return res
end

# ---------------------------------------------------------------- one instance
parse_system(system) = system == "6bus" ? UC.parse_IEEE_JEAS("6bus_JEAS"; N1=2, NumWind=3) :
                                          UC.parse_IEEE_JEAS("118_syst_JEAS"; N1=35, NumWind=91)

"""
    run_instance(inst, system, S, batch, set, ρ, timelimit; iters=3, force=1.0, rule="alt")

Nominal solve, then `iters` rounds of law p_k -> stochastic solve at p_k -> x_k -> next law
(rule "alt": worst law of x_k; rule "kelley": see the header). p_1 is the worst law of x_hat.
After round k: lower bound LB_k = max_j LB[RP(p_j)] <= DDS <= DRP and best candidate
DEEV_best_k = min_j DEEV(x_j). Bounds of Proposition fast-screen after round k:
  U_k   = DEEV(x_hat) - LB_k          (>= VDRS(x_hat) + DVDI)
  L_k   = DEEV(x_hat) - DEEV_best_k   (<= VDRS(x_hat))
  Gap_k = DEEV_best_k - LB_k          (>= VDRS(x_best) + DVDI)
"""
function run_instance(inst, system, S, batch, set, ρ, timelimit; iters=3, force=1.0, rule="alt", polish="none", dds_iters=0)
    polish in ("none", "fix") || error("unknown polish step $polish")
    rule in ("alt", "kelley") || error("unknown rule $rule")
    rule == "kelley" && set != "AVAR" && error("rule kelley is implemented for AVAR only")
    solve(opts; kw...) = (t = time(); r = UC.benders(inst, opts; silent=true, force=force, S=S, batch=batch, gap=GAP, timelimit=timelimit, kw...); (r, time() - t))
    tic() = time()

    (rn, t_saa) = solve(UC.risk_neutral)
    rn isa Tuple || error("SAA solve failed")
    x_hat = rn[5]
    t0 = tic(); Q_hat = scenario_costs(inst, x_hat, S, batch; force=force); t_eval = tic() - t0
    DEEV_hat, p = worst(set, Q_hat, S, ρ)

    LB = -Inf; best = DEEV_hat; t_iter = 0.0
    Qs = [Q_hat]
    rounds = NamedTuple[]
    for k in 1:iters
        (w, tw) = solve(weighted_options(p))
        w isa Tuple || error("weighted SP failed in round $k")
        t0 = tic(); Qk = scenario_costs(inst, w[5], S, batch; force=force)
        DEEV_k, p_next = worst(set, Qk, S, ρ)
        push!(Qs, Qk)
        rule == "kelley" && (p_next = kelley_avar(Qs, ρ)[2])
        te = tic() - t0
        LB = max(LB, w[4]); best = min(best, DEEV_k); t_iter += tw + te
        push!(rounds, (U=DEEV_hat - LB, L=DEEV_hat - best, Gap=best - LB, t=t_iter))
        p = p_next
    end
    dro_opts = set == "KL" ? KL_exact : UC.AVAR
    if polish == "fix"
        (fx, tf) = solve(fixed_commitment(dro_opts, x_hat); ρ=ρ)
        fx isa Tuple || error("fixed-commitment DRO solve failed")
        t0 = tic(); Qf = scenario_costs(inst, fx[5], S, batch; force=force); te = tic() - t0
        DEEV_f, _ = worst(set, Qf, S, ρ)
        push!(Qs, Qf)
        best = min(best, DEEV_f); t_iter += tf + te
        push!(rounds, (U=DEEV_hat - LB, L=DEEV_hat - best, Gap=best - LB, t=t_iter))
    end

    logpath = tempname() * "_dro.log"
    (dr, t_dro) = solve(logged(dro_opts, logpath); ρ=ρ)
    t_d1, t_d01 = time_to_gap(logpath, [0.01 * rn[3], 0.001 * rn[3]])
    rm(logpath; force=true)
    # a solve that ends before the first node line: use the final bounds
    isinf(t_d1) && dr[3] - dr[4] <= 0.01 * rn[3] && (t_d1 = t_dro)
    isinf(t_d01) && dr[3] - dr[4] <= 0.001 * rn[3] && (t_d01 = t_dro)
    dr isa Tuple || error("DRO solve failed")
    QR = scenario_costs(inst, dr[5], S, batch; force=force)
    DEEV_xR, _ = worst(set, QR, S, ρ)
    push!(Qs, QR)

    # optional post-analysis (not part of the test): bounds on DDS and DVDI by the restricted master
    # problem of Section 5, started from all candidates including x_R:
    # DDS_hi = max_p min_{x in J} E_p f(x,s) >= DDS, DDS_lo = max LB[RP(p_k)] <= DDS,
    # DVDI in [DRP_lb - DDS_hi, DRP_ub - DDS_lo].
    post = NamedTuple()
    if dds_iters > 0
        t0 = tic(); DDS_lo = LB; DDS_hi = Inf; n = 0
        tol = 1e-3 * rn[3]
        while true
            τ, pm = dds_master(set, Qs, S, ρ)
            DDS_hi = min(DDS_hi, τ)
            (DDS_hi - DDS_lo <= tol || n >= dds_iters) && break
            (w, _) = solve(weighted_options(pm))
            w isa Tuple || error("weighted SP failed in DDS iteration")
            DDS_lo = max(DDS_lo, w[4]); n += 1
            push!(Qs, scenario_costs(inst, w[5], S, batch; force=force))
        end
        post = (DDS_lo=DDS_lo, DDS_hi=DDS_hi, DVDI_lo=dr[4] - DDS_hi, DVDI_hi=dr[3] - DDS_lo,
                n_dds=n, t_dds=tic() - t0)
    end

    base = (system=system, S=S, batch=batch, set=set, rho=ρ, force=force, rule=rule, polish=polish,
            RP_hat_ub=rn[3], RP_hat_lb=rn[4], DEEV_hat=DEEV_hat,
            DRP_ub=dr[3], DRP_lb=dr[4], DEEV_xR=DEEV_xR,
            VDRS_hat_lo=DEEV_hat - min(dr[3], DEEV_xR), VDRS_hat_hi=DEEV_hat - dr[4],
            same_xR_hat=(dr[5].is_on == x_hat.is_on),
            t_saa=t_saa, t_eval=t_eval, t_dro=t_dro, t_dro_gap1=t_d1, t_dro_gap01=t_d01)
    ext = NamedTuple()
    for (k, r) in enumerate(rounds)
        ext = merge(ext, NamedTuple{Tuple(Symbol.(["U$k", "L$k", "Gap$k", "t$k"]))}((r.U, r.L, r.Gap, r.t)))
    end
    return merge(merge(base, ext), post)
end

function write_row(out, r)
    newfile = !isfile(out)
    open(out, "a") do io
        newfile && println(io, join(string.(keys(r)), ","))
        println(io, join(string.(values(r)), ","))
    end
end

# usage: julia --project=. screen_uc.jl <system> <set> <rhos,comma> <Ss,comma> <batches,comma> <timelimit> <outcsv> [force] [rule] [iters] [polish] [dds_iters]
function main(args)
    system, set = args[1], args[2]
    rhos = parse.(Float64, split(args[3], ","))
    Ss = parse.(Int, split(args[4], ","))
    batches = parse.(Int, split(args[5], ","))
    tl, out = parse(Float64, args[6]), args[7]
    force = length(args) >= 8 ? parse(Float64, args[8]) : 1.0
    rule = length(args) >= 9 ? args[9] : "alt"
    iters = length(args) >= 10 ? parse(Int, args[10]) : 3
    polish = length(args) >= 11 ? args[11] : "none"
    dds_iters = length(args) >= 12 ? parse(Int, args[12]) : 0
    UC.set_solver_Gurobi()
    inst = parse_system(system)
    # warm-up on the small system so that compilation time is not charged to any timer
    warm = parse_system("6bus")
    run_instance(warm, "6bus", 3, 1, set, rhos[1], 30.0; iters=2, force=force, rule=rule, polish=polish, dds_iters=min(dds_iters, 1))
    for S in Ss, b in batches, ρ in rhos
        r = run_instance(inst, system, S, b, set, ρ, tl; iters=iters, force=force, rule=rule, polish=polish, dds_iters=dds_iters)
        write_row(out, r)
        println(join(["$(k)=$(v isa Float64 ? round(v, sigdigits=6) : v)" for (k, v) in pairs(r)], " "))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
