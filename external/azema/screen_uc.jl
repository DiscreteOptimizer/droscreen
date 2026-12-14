# Screening tests of the paper applied to the unit commitment models of
# Azéma, Leclère, van Ackooij (2027), EPSR 263, 113754 (code: github.com/MathisAzema/PSCC-SUC).
#
# Ambiguity sets handled here reweight the S empirical scenarios (finite support):
#   KL   : {p : KL(p || uniform) <= r},  r = chi2_1 quantile(1-2ρ)/(2S)   (their compute_radius_KL)
#   AVAR : {p : 0 <= p_s <= 1/((1-ρ)S), sum p = 1}                       (their master_AVAR_problem)
#
# For a ambiguity set P with nominal law \hat P (uniform weights) the script computes
#   x_hat      nominal (SAA) decision, solved with the authors' Benders code (UC.risk_neutral)
#   DEEV(x)    worst-case expected cost of a fixed first stage, from S dispatch LPs (scenario_costs)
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

Total cost of the first stage `fs` in each of the S training scenarios of `batch`: the commitment cost
(no-load, start-up and shut-down costs of `fs`) plus the cost of an optimal dispatch,

    min   sum_{g,t} c_g q[g,t] + sum_{b,t} (c_shed shed[b,t] + c_curt curt[b,t])
    s.t.  q[g,t] = power_ref[g,t]                                   first-stage units g <= N1
          Pmin_g on[g,t] <= q[g,t] <= Pmax_g on[g,t]                 all units
          f[l,t] = B_l (θ[from(l),t] - θ[to(l),t]),  |f[l,t]| <= Fmax_l   DC lines
          sum_{g at b} q[g,t] + shed[b,t] - curt[b,t] + (flow into b) - (flow out of b) = d[b,t] - force w_s[b,t]

with the wind forecast error w_s of scenario s at the wind buses (the recourse problem of Azéma et al.). Only
the right-hand sides of the balance rows change between scenarios.
"""
function scenario_costs(inst, fs, S, batch; force=1.0)
    T, units, lines = inst.TimeHorizon, inst.Thermalunits, inst.Lines
    G, B, L = length(units), length(inst.Next), length(lines)
    on(g, t) = fs.is_on[g, t + 1]                       # fs holds periods 0..T in columns 1..T+1
    commitment = sum(units[g].ConstTerm * on(g, t) + units[g].StartUpCost * fs.start_up[g, t] +
                     units[g].StartDownCost * fs.start_down[g, t] for g in 1:G for t in 1:T)

    lp = UC.initializeJuMPModel()
    set_silent(lp)
    @variable(lp, q[1:G, 1:T])
    @variable(lp, shed[1:B, 1:T] >= 0)
    @variable(lp, curt[1:B, 1:T] >= 0)
    @variable(lp, θ[1:B, 1:T])
    @variable(lp, f[1:L, 1:T])
    for g in 1:G, t in 1:T
        @constraint(lp, q[g, t] >= units[g].MinPower * on(g, t))
        @constraint(lp, q[g, t] <= units[g].MaxPower * on(g, t))
        g <= inst.N1 && @constraint(lp, q[g, t] == fs.power_ref[g, t + 1])
    end
    for (k, l) in enumerate(lines), t in 1:T
        @constraint(lp, f[k, t] == l.B12 * (θ[l.b1, t] - θ[l.b2, t]))
        @constraint(lp, -l.Fmax <= f[k, t] <= l.Fmax)
    end
    into(b, t) = sum(f[k, t] for (k, l) in enumerate(lines) if l.b2 == b; init=zero(AffExpr))
    out_of(b, t) = sum(f[k, t] for (k, l) in enumerate(lines) if l.b1 == b; init=zero(AffExpr))
    generation(b, t) = sum(q[g, t] for g in 1:G if units[g].Bus == b; init=zero(AffExpr))
    @constraint(lp, balance[b in 1:B, t in 1:T],
                generation(b, t) + shed[b, t] - curt[b, t] + into(b, t) - out_of(b, t) == 0)
    @objective(lp, Min, sum(units[g].LinearTerm * q[g, t] for g in 1:G for t in 1:T) +
                        sum(UC.SHEDDING_COST * shed[b, t] + UC.CURTAILEMENT_COST * curt[b, t] for b in 1:B for t in 1:T))

    w = inst.uncertainty
    costs = zeros(S)
    for (k, s) in enumerate(inst.Training_set[batch][1:S])
        net = [inst.Demandbus[b][t] for b in 1:B, t in 1:T]
        for (j, b) in enumerate(inst.BusWind), t in 1:T
            net[b, t] -= force * w.dev[t] * w.forecast[j][t] * w.error[j][t, s]
        end
        set_normalized_rhs.(balance, net)
        optimize!(lp)
        termination_status(lp) == MOI.OPTIMAL || error("dispatch LP not optimal in scenario $s")
        costs[k] = commitment + objective_value(lp)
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

# ---------------------------------------------------------------- stochastic solve under a law p with the authors' Benders code
# The authors' Benders loop (UC.benders via UC.Options) needs a master problem and a cut callback. For the law
# p on the S scenarios both follow from the extensive form
#     min  fixed + dispatch + sum_s p_s sum_t fuel[s, t]   s.t. fuel[s, t] >= recourse cost of scenario s, period t,
# with the authors' initial master (variables, unit commitment constraints) and their scenario cuts.

"Master problem under the law p: the authors' initial master plus the objective rows of the extensive form."
function weighted_master(p)
    return function (instance; silent=true, ρ=0, S::Int64)
        m = UC.initialize_master_problem(instance; silent=silent, S=S)
        fuel, T = m[:thermal_fuel_cost], instance.TimeHorizon
        expected_fuel = @expression(m, sum(p[s] * fuel[s, t] for t in 1:T for s in 1:S))
        @constraint(m, m[:thermal_cost] >= expected_fuel)
        @constraint(m, m[:obj] >= m[:thermal_fixed_cost] + m[:thermal_cost] + m[:dispatch_first_stage])
        return m
    end
end

"""Recourse results of all S scenarios for the incumbent x (commitment) with first-stage production prod:
the dual recourse LP of the authors' oracle, whose objective depends on the power bounds of x, is set up once
and then solved per scenario by the authors' second-stage routine."""
function scenario_recourse(options, oracle, instance, x, prod; batch, force, S)
    Pmin, Pmax = UC.get_limit_power_solution(instance, x)
    μlo, μhi, net = oracle[:μₘᵢₙ], oracle[:μₘₐₓ], oracle[:network_cost]
    T, flexible = instance.TimeHorizon, instance.N - instance.N1
    bound_terms = sum(μlo[i, t] * Pmin[i, t] - μhi[i, t] * Pmax[i, t] for i in 1:flexible for t in 1:T)
    @objective(oracle, Max, bound_terms + sum(net[t] for t in 1:T))
    return [options.second_stage(instance, options, oracle, prod, Pmin, Pmax; batch=batch, scenario=s, force=force)
            for s in 1:S]
end

"""Cut callback under the law p. It returns the cost of the incumbent and its scenario recourse costs, and adds the
authors' scenario cuts when the master underestimates that cost by more than the relative tolerance gap / 1e4
(the acceptance rule of the authors' Benders code, with the expectation taken under p)."""
function weighted_cut(p)
    return function (cb_data, options, master, oracle, instance, times, x; force, S, batch=1, gap, ρ=0.0)
        cbval(name) = callback_value(cb_data, master[name])
        first_stage = cbval(:thermal_fixed_cost) + cbval(:dispatch_first_stage)
        master_cost = first_stage + cbval(:thermal_cost)
        prod = callback_value.(cb_data, master[:prod_tot_first_stage])
        res = scenario_recourse(options, oracle, instance, x, prod; batch=batch, force=force, S=S)
        push!(times, [r.computation_time for r in res])
        cost = first_stage + sum(p[s] * sum(res[s].objective_value) for s in 1:S)
        cost >= (1 + 0.01 * gap / 100) * master_cost && options._add_optimality_cuts(cb_data, master, instance, res; S=S)
        return cost, [r.objective_value for r in res]
    end
end

"""Options of the authors' Benders code for the stochastic problem under p: their risk-neutral options with the
master, the cut callback and the reported expected fuel cost replaced."""
function weighted_options(p)
    S = length(p)
    getvals = function (instance, master_pb, S, cb_data, on, up, down, tcs)
        v = UC.get_value_variables_SP(instance, master_pb, S, cb_data, on, up, down, tcs)
        N, T = instance.N, instance.TimeHorizon
        idx = N * (T + 1) + 2 * N * T + 2          # position of thermal_cost in UC.get_variables_SP
        v[idx] = sum(p[s] * sum(tcs[s]) for s in 1:S)
        return v
    end
    rn = UC.risk_neutral
    return UC.Options("weighted_SP", weighted_master(p), rn.oracle_problem, rn.second_stage, weighted_cut(p),
                      rn._add_optimality_cuts, rn.get_variables, getvals, rn.compute_uncertainty,
                      rn.results_second_stage, rn.compute_radius)
end

# ---------------------------------------------------------------- reference KL solve without the sign restriction
# The authors' master_KL_problem declares thermal_fuel_cost_KL[s] >= 0, which truncates the dual term
# alpha*(exp((Z_s-beta)/alpha)-1) at zero and overstates the KL worst case. The reference solve uses their
# master with that lower bound removed; everything else (cuts, radius, Benders loop) is the authors' code.
function master_KL_exact(instance; silent=true, ρ=0, S::Int64)
    model = UC.master_KL_problem(instance; silent=silent, ρ=ρ, S=S)
    delete_lower_bound.(model[:thermal_fuel_cost_KL])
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
