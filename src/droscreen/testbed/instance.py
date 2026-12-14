"""Instance data of the two-stage capacitated facility location problem.

Sites i = 1..m and customers k = 1..K lie in the unit square.  Before demand
is known, a capacity u_i in [0, U] is installed at every site, at cost
c_i(u_i); afterwards customer demand is served from the installed
capacities at net cost t_ik - rho per unit (transport cost less a per-unit
revenue rho for served demand, as in a service contract), and unmet demand
costs the penalty pi per unit:

    f(u, s) = sum_i c_i(u_i) + Q(u, d(s)),
    Q(u, d) = min { sum_ik (t_ik - rho) w_ik + pi sum_k e_k :
                    sum_i w_ik + e_k = d_k, sum_k w_ik <= u_i, w, e >= 0 }.

With rho = 0, more capacity is a pure sunk cost unless it avoids the
penalty; with rho large enough that t_ik - rho < 0 for the cheaper sites,
serving demand is itself profitable, so that capacity built to guard
against a rare demand peak can also pay for itself on the samples that do
not see the peak -- the mechanism behind the "peak-pays" case below.

The recourse value Q is convex and piecewise linear in (u, d).  Four
versions differ in the capacity set and the capacity cost:

* ``capacity="continuous"``: u_i in [0, U];
  ``capacity="modules"``: u_i in {0, kappa, 2 kappa, ..., Z kappa}, so
  that there are (Z + 1)^m decisions;
* ``cost="linear"``: c_i(u) = a_i u, piecewise linear and convex (one
  piece);
  ``cost="concave"``: c_i(u) = a_i U^(1 - alpha) u^alpha (economies of
  scale, nonconvex).  For continuous capacities the concave cost is
  represented by its piecewise linear interpolant on ``pieces`` geometric
  breakpoints, which is the function the models optimise and evaluate;
  ``cost="mixed"``: a three-piece capacity cost with marginal cost
  a_i, 3 a_i, a_i on [0, 0.3U], [0.3U, 0.6U], [0.6U, U] -- cheaper first
  capacity, a costlier middle band, cheaper again beyond it -- neither
  convex nor concave (the marginal cost is neither nondecreasing nor
  nonincreasing). Exact for both capacity sets, no interpolation.

The demand scenarios s_1, ..., s_n are vectors d_j = theta_j mu eta_j with a
market level theta_j on a grid, mean demands mu and a fixed spatial pattern
eta_j; they are ordered by total demand, so that the Kolmogorov-Smirnov
band applies to the scalar total demand.  The true law P* puts on scenario
j the normalised density of a mixture of normal laws on theta.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FacilityInstance:
    """One instance; the defaults give the base instance."""

    sites: int = 20
    customers: int = 50
    scenarios: int = 100
    capacity: str = "continuous"      # "continuous" or "modules"
    cost: str = "linear"              # "linear" or "concave"
    penalty: float = 20.0
    revenue: float = 0.0              # per unit served, see module docstring
    holding: float = 0.0              # cost per unit of unused capacity, h * sum_i (u_i - sum_k w_ik)
    law: tuple = ((1.0, 1.0, 0.25),)  # mixture components (weight, mean, sd)
    seed: int = 20261007
    capacity_max: float = 100.0
    module: float = 25.0
    exponent: float = 0.7
    pieces: int = 10
    theta_range: tuple = (0.4, 2.0)
    mixed_slopes: tuple = (1.0, 3.0, 1.0)  # relative marginal cost, "mixed"
    name: str = field(default="base")

    def __post_init__(self):
        generator = np.random.default_rng([self.seed, 0])
        m, K, n = self.sites, self.customers, self.scenarios
        site_xy = generator.random((m, 2))
        customer_xy = generator.random((K, 2))
        distance = np.linalg.norm(site_xy[:, None] - customer_xy[None], axis=2)
        self.transport = distance + generator.uniform(0.2, 0.6, m)[:, None]
        self.unit_cost = generator.uniform(2.0, 4.0, m)
        mean_demand = generator.uniform(5.0, 15.0, K)
        theta = np.linspace(*self.theta_range, n)
        pattern = generator.uniform(0.85, 1.15, (n, K))
        demand = theta[:, None] * mean_demand[None] * pattern
        order = np.argsort(demand.sum(axis=1), kind="stable")
        self.theta = theta[order]
        self.demand = demand[order]
        density = sum(weight * np.exp(-0.5 * ((self.theta - mean) / sd) ** 2)
                      / sd for weight, mean, sd in self.law)
        self.true_p = density / density.sum()
        # Ground metric of the Wasserstein ball: l1 distance of demands.
        self.distance = np.abs(self.demand[:, None] - self.demand[None]).sum(2)
        # Breakpoints of the capacity cost (continuous concave version).
        self.breakpoints = np.concatenate(
            [[0.0], self.capacity_max * np.geomspace(1 / 50, 1, self.pieces)])
        self.levels = (self.module * np.arange(
            int(round(self.capacity_max / self.module)) + 1))
        # Breakpoints of the "mixed" (neither convex nor concave) cost:
        # marginal cost mixed_slopes (times a_i) on three equal-width bands.
        self.mixed_breakpoints = self.capacity_max * np.array(
            [0.0, 1 / 3, 2 / 3, 1.0])
        widths = np.diff(self.mixed_breakpoints) / self.capacity_max
        self.mixed_relvalues = np.concatenate(
            [[0.0], np.cumsum(np.asarray(self.mixed_slopes) * widths)])

    # Capacity cost ---------------------------------------------------------

    def exact_cost(self, u):
        """c_i(u_i) without interpolation, summed over the sites, plus the
        capacity part h * sum_i u_i of the holding cost (the flow part -h w
        enters the recourse through net_transport)."""
        u = np.asarray(u, float)
        return self._exact_cost(u) + self.holding * float(u.sum())

    @property
    def net_transport(self):
        """Per-unit cost of a shipment: transport - revenue - holding (a
        shipped unit no longer idles, which saves h)."""
        return self.transport - self.revenue - self.holding

    def _exact_cost(self, u):
        if self.cost == "linear":
            return float(self.unit_cost @ u)
        if self.cost == "mixed":
            scale = self.unit_cost * self.capacity_max
            return float(sum(
                scale[i] * np.interp(u[i], self.mixed_breakpoints,
                                     self.mixed_relvalues)
                for i in range(self.sites)))
        scale = self.unit_cost * self.capacity_max ** (1 - self.exponent)
        return float(scale @ np.maximum(u, 0) ** self.exponent)

    def capacity_cost(self, u):
        """Capacity cost as optimised: exact (linear, mixed, or any modular
        capacity), or interpolated (continuous concave version)."""
        u = np.asarray(u, float)
        if self.cost in ("linear", "mixed") or self.capacity == "modules":
            return self.exact_cost(u)
        scale = self.unit_cost * self.capacity_max ** (1 - self.exponent)
        values = self.breakpoints ** self.exponent
        return float(sum(scale[i] * np.interp(u[i], self.breakpoints, values)
                         for i in range(self.sites))) + self.holding * float(u.sum())

    def interpolation_error(self):
        """Largest gap between exact and interpolated cost of one site."""
        if self.cost in ("linear", "mixed") or self.capacity == "modules":
            return 0.0
        grid = np.linspace(0, self.capacity_max, 20001)
        values = self.breakpoints ** self.exponent
        gap = grid ** self.exponent - np.interp(grid, self.breakpoints, values)
        return float(self.unit_cost.max()
                     * self.capacity_max ** (1 - self.exponent) * gap.max())

    def decisions_count(self):
        """Number of decisions of the modules version, (Z + 1)^m."""
        return len(self.levels) ** self.sites

    def describe(self):
        """Every field that defines the instance (used as a cache key, see
        ``levels.instance_cache``, and for reports)."""
        return {"name": self.name, "sites": self.sites,
                "customers": self.customers, "scenarios": self.scenarios,
                "capacity": self.capacity, "cost": self.cost,
                "penalty": self.penalty, "revenue": self.revenue,
                "holding": self.holding,
                "law": [list(c) for c in self.law], "seed": self.seed,
                "capacity_max": self.capacity_max, "module": self.module,
                "exponent": self.exponent, "pieces": self.pieces,
                "theta_range": list(self.theta_range),
                "mixed_slopes": list(self.mixed_slopes)}
