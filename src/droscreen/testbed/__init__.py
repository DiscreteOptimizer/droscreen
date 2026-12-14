"""Facility test bed of the paper: two-stage capacitated facility location with a KS band on a finite
support of the market level.

Modules
-------
``instance``    instance data, true law, costs of a given decision
``generators``  the seeded instances and sample streams of the paper
``backend``     solver backend (gurobipy, or highspy for LPs and MIPs without Gurobi)
``model``       sparse model builder on top of the backend
``sets``        ambiguity sets as polytopes (KS band)
``problems``    stochastic and robust programs, scenario costs of fixed capacities
``drp``         the robust program as one LP/MIP (KS dual), solved in ``pipeline``
``pipeline``    the tests of the paper and the reference robust solve on one instance (needs gurobipy)
``ordered``     the ordered-cost test alone
"""
