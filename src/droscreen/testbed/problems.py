"""Stochastic, robust and joint programs of the facility location problem.

All programs share two building blocks: the first stage (capacities u and
their cost, see ``FacilityInstance``) and the recourse of a set of scenarios
(flows w and shortages e).  None of them enumerates decisions.

* ``stochastic``: min_u c(u) + sum_j q_j Q(u, d_j) for weights q >= 0; with
  q = empirical law it is the SAA problem, with a unit vector the scenario
  problem v(s_j), with q = P* the true problem, and with q = p it is the
  oracle of PDDS.
* ``robust``: min_u c(u) + sup_{p in P} sum_j p_j Q(u, d_j), with the inner
  supremum replaced by its LP dual (``Polytope.add_dual``).
* ``joint``: min over u and p in P of c(u) + sum_j p_j Q(u, d_j) - g' p.
  With g = 0 its value is ODDS; with g = (f(x, s_j))_j it is -r(x).  The
  products p_j Q(u, d_j) are written with flows scaled by p_j, which leaves
  the products p_j u_i in the capacity rows.  For modular capacities u_i is
  a sum of binaries times levels, and p_j times a binary is linearised
  exactly; for continuous capacities the McCormick envelope gives a
  relaxation, whose value is a lower bound of the joint minimum.
* ``recourse_values``: Q(u, d_j) for a fixed u and all scenarios.
* ``mean_value_problem``: EV(P) = min_u c(u) + Q(u, d) for one explicit mean
  demand vector d (not a sample index); DEV = min_x sup_P f(x, E_P[s]) brackets
  it from below by sup_P EV(P) and from above by sup_P f(x, E_P[s]) at any
  fixed x (Proposition "Mean value problem" (i)); ``dev_bracket`` computes
  both ends: the lower end at the empirical mean, the upper end by maximising
  the (convex) recourse value over a per-coordinate box relaxation of the mean
  demand set, exactly by corner enumeration -- the box is a relaxation of the
  true set, so this is an upper bound on sup_P f(x, E_P[s]) and hence on DEV,
  not DEV itself; tractable only while the corner count 2^K is small enough
  to enumerate (K = number of customers), never by enumerating decisions u.
"""

import itertools

import numpy as np
import scipy.sparse as sp

from .backend import get_backend

from .model import Model


def first_stage(model, instance):
    """Capacity variables u and their cost (plus h u of the holding cost);
    returns a dict of indices."""
    stage = _first_stage(model, instance)
    if instance.holding:
        cost = np.concatenate(model._cost)[stage["u"]]
        model.set_cost(stage["u"], cost + instance.holding)
    return stage


def _first_stage(model, instance):
    m = instance.sites
    a = instance.unit_cost
    if instance.capacity == "modules":
        levels = instance.levels
        if instance.cost == "linear":
            cost = a[:, None] * levels[None]
        elif instance.cost == "mixed":
            cost = a[:, None] * instance.capacity_max * np.interp(
                levels, instance.mixed_breakpoints,
                instance.mixed_relvalues)[None, :]
        else:
            scale = a * instance.capacity_max ** (1 - instance.exponent)
            cost = scale[:, None] * levels[None] ** instance.exponent
        choice = model.add_variables((m, len(levels)), 0, 1, cost,
                                     integer=True)
        u = model.add_variables(m, 0, instance.capacity_max)
        width = len(levels)
        site = np.repeat(np.arange(m), width)
        model.add_constraints(m, site, choice.ravel(), np.ones(m * width),
                              1, 1)
        model.add_constraints(m, np.concatenate([site, np.arange(m)]),
                              np.concatenate([choice.ravel(), u]),
                              np.concatenate([np.tile(levels, m),
                                              -np.ones(m)]), 0, 0)
        return {"u": u, "choice": choice}
    if instance.cost == "linear":
        return {"u": model.add_variables(m, 0, instance.capacity_max, a)}
    if instance.cost == "mixed":
        # Neither convex nor concave, continuous capacity: general
        # piecewise linear model (SOS2 by segment-selecting binaries),
        # since the incremental (concave-only) encoding below is not valid
        # for a non-monotone marginal cost.
        points = instance.mixed_breakpoints
        values = instance.unit_cost[:, None] * instance.capacity_max \
            * instance.mixed_relvalues[None, :]
        breaks = len(points)
        pieces = breaks - 1
        lam = model.add_variables((m, breaks), 0, 1, values)
        active = model.add_variables((m, pieces), 0, 1, 0.0, integer=True)
        u = model.add_variables(m, 0, instance.capacity_max)
        site_b = np.repeat(np.arange(m), breaks)
        site_s = np.repeat(np.arange(m), pieces)
        # sum_l lam[i, l] = 1.
        model.add_constraints(m, site_b, lam.ravel(), np.ones(m * breaks),
                              1, 1)
        # u_i = sum_l lam[i, l] * points[l].
        model.add_constraints(m, np.concatenate([site_b, np.arange(m)]),
                              np.concatenate([lam.ravel(), u]),
                              np.concatenate([np.tile(points, m),
                                              -np.ones(m)]), 0, 0)
        # sum_s active[i, s] = 1 (exactly one segment selected).
        model.add_constraints(m, site_s, active.ravel(), np.ones(m * pieces),
                              1, 1)
        # lam[i, 0] <= active[i, 0]; lam[i, pieces] <= active[i, pieces-1];
        # lam[i, l] <= active[i, l-1] + active[i, l] for interior l.
        model.add_constraints(m, np.concatenate([np.arange(m), np.arange(m)]),
                              np.concatenate([lam[:, 0], active[:, 0]]),
                              np.concatenate([np.ones(m), -np.ones(m)]),
                              -np.inf, 0)
        model.add_constraints(m, np.concatenate([np.arange(m), np.arange(m)]),
                              np.concatenate([lam[:, -1], active[:, -1]]),
                              np.concatenate([np.ones(m), -np.ones(m)]),
                              -np.inf, 0)
        if pieces > 1:
            count = m * (pieces - 1)
            model.add_constraints(
                count, np.concatenate([np.arange(count)] * 3),
                np.concatenate([lam[:, 1:-1].ravel(),
                               active[:, :-1].ravel(),
                               active[:, 1:].ravel()]),
                np.concatenate([np.ones(count), -np.ones(count),
                               -np.ones(count)]),
                -np.inf, 0)
        return {"u": u}
    # Concave cost, continuous capacity: incremental piecewise linear model.
    points = instance.breakpoints
    lengths = np.diff(points)
    scale = a * instance.capacity_max ** (1 - instance.exponent)
    values = scale[:, None] * points[None] ** instance.exponent
    pieces = len(lengths)
    fill = model.add_variables((m, pieces), 0, 1, np.diff(values, axis=1))
    active = model.add_variables((m, pieces - 1), 0, 1, 0.0, integer=True)
    u = model.add_variables(m, 0, instance.capacity_max)
    site = np.repeat(np.arange(m), pieces)
    model.add_constraints(m, np.concatenate([site, np.arange(m)]),
                          np.concatenate([fill.ravel(), u]),
                          np.concatenate([np.tile(lengths, m), -np.ones(m)]),
                          0, 0)
    count = m * (pieces - 1)
    rows = np.arange(count)
    # fill[s + 1] <= active[s] <= fill[s]: segments are used in order.
    model.add_constraints(count, np.concatenate([rows, rows]),
                          np.concatenate([fill[:, 1:].ravel(),
                                          active.ravel()]),
                          np.concatenate([np.ones(count), -np.ones(count)]),
                          -np.inf, 0)
    model.add_constraints(count, np.concatenate([rows, rows]),
                          np.concatenate([active.ravel(),
                                          fill[:, :-1].ravel()]),
                          np.concatenate([np.ones(count), -np.ones(count)]),
                          -np.inf, 0)
    return {"u": u}


def recourse(model, instance, scenarios, capacity, demand_scale=None,
             weights=None, demand=None):
    """Flows and shortages of the given scenarios.

    ``capacity`` is either an index array of u (one capacity row per site
    and scenario: sum_k w <= u) or an array of shape (len(scenarios), m) of
    variable indices that replace u (scaled capacities of the joint
    program).  ``demand_scale`` (variable indices, one per scenario) makes
    the demand right-hand side d_j times that variable.  ``weights`` scale
    the objective coefficients of each scenario.  ``demand``, if given, is
    an explicit (len(scenarios), K) array used instead of indexing
    ``instance.demand`` by ``scenarios`` (only its length is then used), for
    scenarios that are not part of the instance's scenario grid (e.g. a mean
    demand vector, Proposition "Mean value problem").  Returns (w, e).
    """
    m, K = instance.sites, instance.customers
    count = len(scenarios)
    net_transport = instance.net_transport
    cost_w = np.broadcast_to(net_transport, (count, m, K)).copy()
    cost_e = np.full((count, K), float(instance.penalty))
    if weights is not None:
        cost_w *= np.asarray(weights)[:, None, None]
        cost_e *= np.asarray(weights)[:, None]
    w = model.add_variables((count, m, K), 0, np.inf, cost_w)
    e = model.add_variables((count, K), 0, np.inf, cost_e)
    demand = instance.demand[scenarios] if demand is None else np.asarray(
        demand, float)
    # Demand rows: sum_i w[j, i, k] + e[j, k] (- d_jk scale_j) = d_jk or 0.
    block = np.arange(count * K).reshape(count, K)
    rows = [np.repeat(block, m, axis=1).ravel(), block.ravel()]
    cols = [w.transpose(0, 2, 1).ravel(), e.ravel()]
    vals = [np.ones(count * K * m), np.ones(count * K)]
    if demand_scale is None:
        rhs = demand.ravel()
    else:
        rows.append(block.ravel())
        cols.append(np.repeat(np.asarray(demand_scale), K))
        vals.append(-demand.ravel())
        rhs = 0.0
    model.add_constraints(count * K, np.concatenate(rows),
                          np.concatenate(cols), np.concatenate(vals), rhs,
                          rhs)
    # Capacity rows: sum_k w[j, i, k] - capacity <= 0.
    block = np.arange(count * m).reshape(count, m)
    rows = [np.repeat(block, K, axis=1).ravel(), block.ravel()]
    cols = [w.ravel(), (np.broadcast_to(capacity, (count, m)).ravel()
                        if np.ndim(capacity) == 1 else
                        np.asarray(capacity).ravel())]
    vals = [np.ones(count * m * K), -np.ones(count * m)]
    model.add_constraints(count * m, np.concatenate(rows),
                          np.concatenate(cols), np.concatenate(vals),
                          -np.inf, 0.0)
    return w, e


def _scenario_costs(model, instance, w, e):
    """Variables theta_j = sum (t - rho) w_j + pi sum e_j, one per scenario."""
    count, m, K = w.shape
    net_transport = instance.net_transport
    theta = model.add_variables(count, -np.inf, np.inf)
    rows = np.concatenate([np.arange(count), np.repeat(np.arange(count), m * K),
                           np.repeat(np.arange(count), K)])
    cols = np.concatenate([theta, w.ravel(), e.ravel()])
    vals = np.concatenate([np.ones(count),
                           -np.tile(net_transport.ravel(), count),
                           -np.full(count * K, instance.penalty)])
    model.add_constraints(count, rows, cols, vals, 0, 0)
    return theta


def stochastic(instance, weights, time_limit=600.0, gap=1e-4):
    """min_u c(u) + sum_j weights_j Q(u, d_j); returns (solution, u)."""
    weights = np.asarray(weights, float)
    scenarios = np.flatnonzero(weights > 0)
    model = Model()
    stage = first_stage(model, instance)
    recourse(model, instance, scenarios, stage["u"],
             weights=weights[scenarios])
    solution = model.solve(time_limit, gap)
    return solution, _capacity(solution, stage)


def robust(instance, polytope, time_limit=600.0, gap=1e-4):
    """min_u c(u) + sup_{p in P} sum_j p_j Q(u, d_j) as one program."""
    model = Model()
    stage = first_stage(model, instance)
    scenarios = np.arange(instance.scenarios)
    w, e = recourse(model, instance, scenarios, stage["u"])
    model.set_cost(np.concatenate([w.ravel(), e.ravel()]), 0.0)
    theta = _scenario_costs(model, instance, w, e)
    polytope.add_dual(model, theta)
    solution = model.solve(time_limit, gap)
    return solution, _capacity(solution, stage)


def joint(instance, polytope, reference=None, time_limit=600.0, gap=1e-4,
          largest=None):
    """min over u and p in P of c(u) + sum_j p_j Q(u, d_j) - reference' p.

    Returns (solution, u, p, exact).  ``exact`` is False for continuous
    capacities, where the McCormick envelope makes the value a lower bound
    of the joint minimum.  ``largest`` are upper bounds of p_j over the set
    (computed if not given).
    """
    n, m = instance.scenarios, instance.sites
    model = Model()
    stage = first_stage(model, instance)
    p = polytope.add_primal(model)
    if reference is not None:
        model.set_cost(p, -np.asarray(reference, float))
    if largest is None:
        largest = polytope.largest_masses()
    largest = np.minimum(np.asarray(largest, float), 1.0)
    scenarios = np.arange(n)
    if instance.capacity == "modules":
        choice = stage["choice"]
        width = choice.shape[1]
        # product[j, i, l] = p_j * choice[i, l], exact since choice is binary.
        product = model.add_variables((n, m, width), 0, np.inf)
        count = n * m * width
        rows = np.arange(count)
        p_of = np.repeat(p, m * width)
        choice_of = np.tile(choice.ravel(), n)
        upper_p = np.repeat(largest, m * width)
        # product <= p_j; product <= largest_j choice; product >= p_j -
        # largest_j (1 - choice).
        model.add_constraints(count, np.concatenate([rows, rows]),
                              np.concatenate([product.ravel(), p_of]),
                              np.concatenate([np.ones(count),
                                              -np.ones(count)]),
                              -np.inf, 0)
        model.add_constraints(count, np.concatenate([rows, rows]),
                              np.concatenate([product.ravel(), choice_of]),
                              np.concatenate([np.ones(count), -upper_p]),
                              -np.inf, 0)
        model.add_constraints(count, np.concatenate([rows, rows, rows]),
                              np.concatenate([product.ravel(), p_of,
                                              choice_of]),
                              np.concatenate([np.ones(count), -np.ones(count),
                                              -upper_p]),
                              -upper_p, np.inf)
        # sum_l product[j, i, l] = p_j (valid since sum_l choice = 1).
        rows = np.repeat(np.arange(n * m), width)
        model.add_constraints(n * m,
                              np.concatenate([rows, np.arange(n * m)]),
                              np.concatenate([product.ravel(),
                                              np.repeat(p, m)]),
                              np.concatenate([np.ones(n * m * width),
                                              -np.ones(n * m)]), 0, 0)
        # Scaled capacity p_j u_i = sum_l level_l product[j, i, l].
        scaled = model.add_variables((n, m), 0, np.inf)
        rows = np.repeat(np.arange(n * m), width)
        model.add_constraints(
            n * m, np.concatenate([rows, np.arange(n * m)]),
            np.concatenate([product.ravel(), scaled.ravel()]),
            np.concatenate([np.tile(instance.levels, n * m),
                            -np.ones(n * m)]), 0, 0)
        exact = True
    else:
        u = stage["u"]
        cap = instance.capacity_max
        scaled = model.add_variables((n, m), 0, np.inf)
        count = n * m
        rows = np.arange(count)
        p_of = np.repeat(p, m)
        u_of = np.tile(u, n)
        bound_p = np.repeat(largest, m)
        # McCormick envelope of scaled = p_j u_i on [0, largest] x [0, cap].
        model.add_constraints(count, np.concatenate([rows, rows]),
                              np.concatenate([scaled.ravel(), p_of]),
                              np.concatenate([np.ones(count),
                                              -np.full(count, cap)]),
                              -np.inf, 0)
        model.add_constraints(count, np.concatenate([rows, rows]),
                              np.concatenate([scaled.ravel(), u_of]),
                              np.concatenate([np.ones(count), -bound_p]),
                              -np.inf, 0)
        model.add_constraints(count, np.concatenate([rows, rows, rows]),
                              np.concatenate([scaled.ravel(), p_of, u_of]),
                              np.concatenate([np.ones(count),
                                              -np.full(count, cap),
                                              -bound_p]),
                              -cap * bound_p, np.inf)
        exact = False
    recourse(model, instance, scenarios, scaled, demand_scale=p)
    solution = model.solve(time_limit, gap)
    p_value = None if solution.x is None else solution.x[p]
    return solution, _capacity(solution, stage), p_value, exact


def recourse_values(instance, u, time_limit=600.0):
    """Q(u, d_j) for all scenarios j at fixed capacities u."""
    n, m, K = instance.scenarios, instance.sites, instance.customers
    model = Model()
    capacity = model.add_variables(m, np.asarray(u, float),
                                   np.asarray(u, float))
    w, e = recourse(model, instance, np.arange(n), capacity)
    solution = model.solve(time_limit, 0.0)
    if not solution.optimal:
        raise RuntimeError(f"recourse LP: {solution.message}")
    flows = solution.x[w].reshape(n, m * K)
    shortages = solution.x[e]
    net_transport = instance.net_transport
    return flows @ net_transport.ravel() + instance.penalty * \
        shortages.sum(axis=1)


def costs(instance, u):
    """f(u, s_j) for all scenarios: capacity cost plus recourse value."""
    return instance.capacity_cost(u) + recourse_values(instance, u)


def mean_value_problem(instance, demand_row, time_limit=600.0, gap=1e-4):
    """EV(P) = min_u c(u) + Q(u, d) for one explicit mean demand vector d."""
    model = Model()
    stage = first_stage(model, instance)
    recourse(model, instance, [0], stage["u"],
             demand=np.asarray(demand_row, float)[None, :])
    solution = model.solve(time_limit, gap)
    return solution, _capacity(solution, stage)


def demand_box(instance, polytope):
    """Per-coordinate bounds of the mean demand set D = {sum_j p_j d_j :
    p in the ambiguity set}, i.e. of mu(P): one support/infimum LP per
    customer (Polytope.support/infimum applied to that column of the demand
    matrix). D subseteq the box these bound, with equality only if the
    bounds are attained by a common p, which need not hold."""
    K = instance.customers
    lower = np.empty(K)
    upper = np.empty(K)
    for k in range(K):
        lower[k] = polytope.infimum(instance.demand[:, k])[0]
        upper[k] = polytope.support(instance.demand[:, k])[0]
    return lower, upper


def recourse_oracle(instance):
    """Fixed sparse data of the recourse LP Q(u, d) = min_{w,e>=0}{...},
    reused across many (u, d) pairs by the box-corner search of
    ``dev_bracket`` without rebuilding a ``Model`` each time."""
    m, K = instance.sites, instance.customers
    net_transport = instance.net_transport
    cost = np.concatenate([net_transport.ravel(), np.full(K, instance.penalty)])
    rows_eq, cols_eq, vals_eq = [], [], []
    for k in range(K):
        for i in range(m):
            rows_eq.append(k); cols_eq.append(i * K + k); vals_eq.append(1.0)
        rows_eq.append(k); cols_eq.append(m * K + k); vals_eq.append(1.0)
    a_eq = sp.csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(K, m * K + K))
    rows_ub = np.repeat(np.arange(m), K)
    cols_ub = (np.arange(m)[:, None] * K + np.arange(K)[None, :]).ravel()
    a_ub = sp.csr_matrix((np.ones(m * K), (rows_ub, cols_ub)),
                         shape=(m, m * K + K))

    def solve(u, d):
        result = get_backend().solve_lp(
            cost, A_ub=a_ub, b_ub=u, A_eq=a_eq, b_eq=d, bounds=(0, None),
            tag="problems.recourse")
        if result.status != "optimal":
            raise RuntimeError(f"recourse_oracle: solver status "
                               f"{result.status}")
        return result.value

    return solve


def dev_bracket(instance, polytope, estimate, candidates, time_limit=600.0,
               gap=1e-4, max_corners=1 << 20):
    """Bracket on DEV = min_x sup_P f(x, E_P[s]) (Definition "Levels and
    derived quantities", eq:dev) and a reference decision for DEEV(x_bar).

    Lower end, EV(hat P) <= sup_P EV(P) <= DEV (Proposition "Mean value
    problem" (i)): EV(P) = min_u c(u) + Q(u, d) at the sample's mean demand
    d = sum_j estimate_j d_j, a single instance of ``mean_value_problem``.

    Upper end, DEV <= min over ``candidates`` of c(x) + sup_{d in box} Q(x, d)
    (same proposition, part (i), at a fixed x): the box is the per-coordinate
    relaxation of the true mean demand set D (``demand_box``), so this is an
    upper bound on sup_P f(x, E_P[s]) and hence, for every candidate x, a
    valid upper bound on DEV; the maximum over the box of the convex
    (piecewise-linear) recourse value is attained at a corner, enumerated
    exactly while 2^K <= max_corners (K = number of customers), where it
    gives the exact value of the box relaxation, not of DEV itself. Returns
    None for the upper end and for x_bar if 2^K exceeds ``max_corners``.

    ``x_bar``, the candidate attaining the smaller upper bound, is reported
    as a reference decision for DEEV(x_bar); it need not minimise DEV
    exactly, since an exact minimiser is at least as hard as this bound.
    """
    mean_demand = np.asarray(estimate, float) @ instance.demand
    solution, _ = mean_value_problem(instance, mean_demand, time_limit, gap)
    lower = solution.objective
    K = instance.customers
    upper, x_bar = None, None
    if 2 ** K <= max_corners:
        box_lower, box_upper = demand_box(instance, polytope)
        oracle = recourse_oracle(instance)
        signs = np.array(list(itertools.product([0, 1], repeat=K)), dtype=bool)
        corners = np.where(signs, box_upper[None, :], box_lower[None, :])
        for u in candidates:
            worst = max(oracle(np.asarray(u, float), d) for d in corners)
            value = instance.capacity_cost(u) + worst
            if upper is None or value < upper:
                upper, x_bar = value, u
    return lower, upper, x_bar


def _capacity(solution, stage):
    if solution.x is None:
        return None
    u = solution.x[stage["u"]]
    if "choice" in stage:
        # Snap to the module levels selected by the binaries.
        return u.round(9)
    return u
