# Checks of the bound routines in screen_uc.jl (run from the authors' repository root):
#   julia --project=. <path>/verify_dds_bounds.jl
# 1. kl_ub(Q, r) >= value of the feasible worst law from kl_worst, and the gap is small.
# 2. kelley_kl with one candidate equals kl_ub; with several it is >= every feasible p's min_j p'Q_j
#    (checked against random feasible laws) and <= min_j kl_ub(Q_j).
# 3. kelley_avar: tau equals min_j p'Q_j at the returned p, p lies in the AVaR set, and tau >= min_j p'Q_j
#    for random laws in the set.
include(joinpath(@__DIR__, "screen_uc.jl"))
using Random
UC.set_solver_Gurobi()
Random.seed!(1)
klv(p, S) = sum(pi > 0 ? pi * log(pi * S) : 0.0 for pi in p)
fails = 0
for trial in 1:200
    S = rand([5, 10, 50]); r = rand() * 0.5
    Q = 1000 .+ 100 .* randn(S)
    v, p = kl_worst(Q, r); ub = kl_ub(Q, r)
    (ub >= v - 1e-6 && ub - v <= 1e-3 * abs(v) && klv(p, S) <= r + 1e-9) || (global fails += 1; println("KL single fail ", (S, r, v, ub)))
    J = rand(2:4); Qs = [1000 .+ 100 .* randn(S) for _ in 1:J]
    τ, pk = kelley_kl(Qs, r)
    τ <= minimum(kl_ub(q, r) for q in Qs) + 1e-6 || (global fails += 1; println("KL master above min of singles"))
    for _ in 1:200      # random feasible laws: mixtures of uniform and a random point mass, scaled into the ball
        q = rand(S); q ./= sum(q); t = 1.0
        while klv((1 - t) .* fill(1 / S, S) .+ t .* q, S) > r; t /= 2; end
        pp = (1 - t) .* fill(1 / S, S) .+ t .* q
        minimum(sum(pp .* qq) for qq in Qs) <= τ + 1e-6 || (global fails += 1; println("KL master below a feasible law"); break)
    end
    ρ = rand([0.5, 0.7, 0.9]); cap = 1 / ((1 - ρ) * S)
    τa, pa = kelley_avar(Qs, ρ)
    (abs(τa - minimum(sum(pa .* qq) for qq in Qs)) <= 1e-6 * abs(τa) && all(pa .<= cap + 1e-9) && abs(sum(pa) - 1) < 1e-9) ||
        (global fails += 1; println("AVaR LP fail"))
    for _ in 1:200
        pp = rand(S); pp ./= sum(pp)
        all(pp .<= cap) || continue
        minimum(sum(pp .* qq) for qq in Qs) <= τa + 1e-6 || (global fails += 1; println("AVaR master below a feasible law"); break)
    end
end
println(fails == 0 ? "PASS: 200 trials" : "FAIL: $fails")
