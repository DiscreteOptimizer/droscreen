"""One entry point for every LP and MIP solve of the study.

Two implementations share one interface: ``GurobiBackend`` (gurobipy matrix
API, one shared ``Env`` per process) and ``HighsBackend`` (highspy). Both run
single-threaded with seed 0 and map the same tolerances. Arguments follow
``scipy.optimize.linprog`` (LP) and ``scipy.optimize.milp`` (MIP).

Bound semantics. ``SolveResult.bound`` is a valid dual bound in the sense of
the problem: a lower bound for ``sense="min"`` and an upper bound for
``sense="max"``. ``value`` is the objective of the returned point; it is a
valid bound only when ``value_type == "lp_optimum"``.

Every solve appends one entry to the process-wide audit log ``AUDIT``
(in memory and, if ``DROSCREEN_AUDIT_LOG`` names a file, one JSON line per call).

Environment variables read when a backend is created:
``DROSCREEN_BACKEND`` (``"gurobi"`` or ``"highs"``, default ``"gurobi"``),
``DROSCREEN_SOLVER_LOG`` (solver log file) and ``DROSCREEN_AUDIT_LOG`` (audit JSONL file).
"""

from __future__ import annotations

import collections
import itertools
import json
import math
import os
import threading
import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint

STATUSES = ("optimal", "time_limit", "user_stop", "infeasible", "unbounded",
            "numeric", "error")

_INFINITY = 1e100      # solver values at or beyond this magnitude are infinite
_START_TOL = 1e-6      # tolerance of the start feasibility check


@dataclass(frozen=True)
class SolveResult:
    status: str
    sense: str
    value: float | None
    value_type: str | None
    bound: float | None
    x: np.ndarray | None
    duals: np.ndarray | None
    runtime: float
    work: float | None
    nodes: int | None
    threads: int
    call_id: str
    tag: str
    start_accepted: bool | None
    trajectory: tuple | None = None   # ((runtime, work, bound, value), ...)


class Backend(Protocol):
    name: str
    version: str

    def solve_lp(self, c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                 bounds=None, *, sense="min", time_limit=None, tol=1e-9,
                 presolve=True, tag="") -> SolveResult: ...

    def solve_milp(self, c, constraints, integrality, bounds=None, *,
                   sense="min", time_limit=None, mip_gap=0.0,
                   mip_gap_abs=1e-9, tol=1e-9, start=None, best_bd_stop=None,
                   best_obj_stop=None, objective_bound=None, trajectory=False,
                   presolve=True, tag="") -> SolveResult: ...


# Audit log -------------------------------------------------------------------

class AuditLog:
    """Process-wide record of solver calls.

    The last ``maxlen`` entries are kept in memory. If ``path`` is set, every
    entry is also appended to that file as one JSON line and flushed.
    ``mark()`` and ``since(mark)`` collect the entries of a code section.
    """

    def __init__(self, path=None, maxlen=100_000):
        self.entries = collections.deque(maxlen=maxlen)
        self.count = 0
        self._path = None
        self._handle = None
        self._lock = threading.Lock()
        self.set_path(path)

    def set_path(self, path):
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self._path = None if path in (None, "") else os.fspath(path)

    @property
    def path(self):
        return self._path

    def write(self, entry):
        with self._lock:
            entry = dict(entry, seq=self.count)
            self.count += 1
            self.entries.append(entry)
            if self._path is not None:
                if self._handle is None:
                    directory = os.path.dirname(self._path)
                    if directory:
                        os.makedirs(directory, exist_ok=True)
                    self._handle = open(self._path, "a", encoding="utf-8")
                self._handle.write(json.dumps(entry, default=_json_default)
                                   + "\n")
                self._handle.flush()

    def mark(self):
        return self.count

    def since(self, mark):
        """Entries written after ``mark`` that are still held in memory."""
        return [entry for entry in self.entries if entry["seq"] >= mark]


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


AUDIT = AuditLog(os.environ.get("DROSCREEN_AUDIT_LOG"))

_PROCESS_TOKEN = uuid.uuid4().hex[:12]
_CALLS = itertools.count(1)


def _next_call_id():
    return f"{_PROCESS_TOKEN}-{next(_CALLS):07d}"


# Problem normalisation -------------------------------------------------------

@dataclass
class _Problem:
    """Rows ``row_lower <= A x <= row_upper`` in the variable space of the
    caller; ``c`` in the sense of the caller. The first ``user_rows`` rows are
    the caller's constraints, further rows are added by the backend."""

    c: np.ndarray
    A: sp.csr_matrix
    row_lower: np.ndarray
    row_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    integer: np.ndarray
    sense: str
    user_rows: int

    @property
    def n(self):
        return self.c.size

    @property
    def is_mip(self):
        return bool(self.integer.any())

    def add_objective_bound(self, value):
        """Row c x >= value (min) or c x <= value (max)."""
        row = sp.csr_matrix(self.c.reshape(1, -1))
        low, up = ((float(value), np.inf) if self.sense == "min"
                   else (-np.inf, float(value)))
        self.A = sp.vstack([self.A, row], format="csr")
        self.row_lower = np.append(self.row_lower, low)
        self.row_upper = np.append(self.row_upper, up)


def _check_sense(sense):
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', not {sense!r}")


def _as_csr(A, n, name):
    if A is None:
        return sp.csr_matrix((0, n))
    if sp.issparse(A):
        matrix = sp.csr_matrix(A, dtype=float)
    else:
        matrix = sp.csr_matrix(np.atleast_2d(np.asarray(A, dtype=float)))
    if matrix.shape[1] != n:
        raise ValueError(f"{name} has {matrix.shape[1]} columns, expected {n}")
    return matrix


def _vector(values, size, name):
    if values is None:
        if size:
            raise ValueError(f"{name} is required")
        return np.zeros(0)
    vector = np.broadcast_to(np.asarray(values, dtype=float), (size,))
    return np.array(vector, dtype=float)


def _bounds(bounds, n):
    """Variable bounds in the conventions of linprog and milp."""
    if bounds is None:
        return np.zeros(n), np.full(n, np.inf)
    if isinstance(bounds, Bounds):
        lower = np.broadcast_to(np.asarray(bounds.lb, float), (n,))
        upper = np.broadcast_to(np.asarray(bounds.ub, float), (n,))
        return np.array(lower), np.array(upper)
    pairs = np.array(bounds, dtype=object)
    if pairs.ndim == 1 and pairs.size == 2:
        pairs = np.tile(pairs, (n, 1))
    if pairs.shape != (n, 2):
        raise ValueError(f"bounds of shape {pairs.shape}, expected ({n}, 2)")
    lower = np.array([-np.inf if v is None else float(v) for v in pairs[:, 0]])
    upper = np.array([np.inf if v is None else float(v) for v in pairs[:, 1]])
    return lower, upper


def _constraint_items(constraints):
    if constraints is None:
        return []
    if isinstance(constraints, LinearConstraint):
        return [constraints]
    items = list(constraints)
    if (len(items) == 3 and not isinstance(items[0], (LinearConstraint, tuple))
            and not (isinstance(items[0], list) and items[0]
                     and isinstance(items[0][0], LinearConstraint))):
        return [LinearConstraint(*items)]
    return [item if isinstance(item, LinearConstraint)
            else LinearConstraint(*item) for item in items]


def _lp_problem(c, A_ub, b_ub, A_eq, b_eq, bounds, sense):
    _check_sense(sense)
    c = np.asarray(c, dtype=float).ravel()
    n = c.size
    A_ub, A_eq = _as_csr(A_ub, n, "A_ub"), _as_csr(A_eq, n, "A_eq")
    b_ub = _vector(b_ub, A_ub.shape[0], "b_ub")
    b_eq = _vector(b_eq, A_eq.shape[0], "b_eq")
    lower, upper = _bounds(bounds, n)
    A = sp.vstack([A_ub, A_eq], format="csr")
    return _Problem(c, A, np.concatenate([np.full(b_ub.size, -np.inf), b_eq]),
                    np.concatenate([b_ub, b_eq]), lower, upper,
                    np.zeros(n, dtype=bool), sense, A.shape[0])


def _milp_problem(c, constraints, integrality, bounds, sense):
    _check_sense(sense)
    c = np.asarray(c, dtype=float).ravel()
    n = c.size
    blocks, lows, ups = [], [], []
    for item in _constraint_items(constraints):
        matrix = _as_csr(item.A, n, "constraint matrix")
        rows = matrix.shape[0]
        blocks.append(matrix)
        lows.append(np.broadcast_to(np.asarray(item.lb, float), (rows,)))
        ups.append(np.broadcast_to(np.asarray(item.ub, float), (rows,)))
    A = (sp.vstack(blocks, format="csr") if blocks
         else sp.csr_matrix((0, n)))
    kinds = np.broadcast_to(
        np.asarray(0 if integrality is None else integrality), (n,))
    if np.any((kinds != 0) & (kinds != 1)):
        raise NotImplementedError("only integrality 0 and 1 are supported")
    lower, upper = _bounds(bounds, n)
    return _Problem(c, A,
                    np.concatenate(lows) if lows else np.zeros(0),
                    np.concatenate(ups) if ups else np.zeros(0),
                    lower, upper, kinds.astype(bool), sense, A.shape[0])


def _start_feasible(problem, start):
    """True if ``start`` satisfies all rows, bounds and integrality within
    ``_START_TOL`` (relative for large right-hand sides); None for a
    partial start (NaN entries)."""
    x = np.asarray(start, dtype=float)
    if np.isnan(x).any():
        return None
    tol = _START_TOL
    if np.any(x < problem.lower - tol * (1 + np.abs(problem.lower))):
        return False
    if np.any(x > problem.upper + tol * (1 + np.abs(problem.upper))):
        return False
    frac = np.abs(x - np.round(x))[problem.integer]
    if np.any(frac > tol):
        return False
    activity = problem.A @ x
    with np.errstate(invalid="ignore"):
        low_ok = activity >= problem.row_lower - tol * (
            1 + np.abs(problem.row_lower))
        up_ok = activity <= problem.row_upper + tol * (
            1 + np.abs(problem.row_upper))
    return bool(np.all(low_ok | np.isneginf(problem.row_lower))
                and np.all(up_ok | np.isposinf(problem.row_upper)))


def _finite(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or abs(value) >= _INFINITY:
        return None
    return value


# Shared bookkeeping ----------------------------------------------------------

class _BaseBackend:
    name = ""
    version = ""

    def solve_lp(self, c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                 bounds=None, *, sense="min", time_limit=None, tol=1e-9,
                 presolve=True, tag=""):
        problem = _lp_problem(c, A_ub, b_ub, A_eq, b_eq, bounds, sense)
        return self._run(problem, "lp", tag=tag, time_limit=time_limit,
                         tol=tol, mip_gap=0.0, mip_gap_abs=1e-9, start=None,
                         best_bd_stop=None, best_obj_stop=None,
                         trajectory=False, presolve=presolve)

    def solve_milp(self, c, constraints, integrality, bounds=None, *,
                   sense="min", time_limit=None, mip_gap=0.0,
                   mip_gap_abs=1e-9, tol=1e-9, start=None, best_bd_stop=None,
                   best_obj_stop=None, objective_bound=None, trajectory=False,
                   presolve=True, tag=""):
        problem = _milp_problem(c, constraints, integrality, bounds, sense)
        if objective_bound is not None:
            problem.add_objective_bound(objective_bound)
        if start is not None:
            start = np.asarray(start, dtype=float).ravel()
            if start.size != problem.n:
                raise ValueError(f"start has {start.size} entries, "
                                 f"expected {problem.n}")
        return self._run(problem, "milp", tag=tag, time_limit=time_limit,
                         tol=tol, mip_gap=mip_gap, mip_gap_abs=mip_gap_abs,
                         start=start, best_bd_stop=best_bd_stop,
                         best_obj_stop=best_obj_stop, trajectory=trajectory,
                         presolve=presolve)

    def _run(self, problem, kind, *, tag, time_limit, **options):
        out = self._solve(problem, time_limit=time_limit, **options)
        if out.pop("ambiguous", False) and options.get("presolve", True):
            # The solver could not separate infeasible from unbounded; one
            # solve without presolve settles it.
            first = out["raw_status"]
            retry = dict(options, presolve=False)
            out = self._solve(problem, time_limit=time_limit, **retry)
            out.pop("ambiguous", None)
            out["raw_status"] = f"{first} -> {out['raw_status']}"
        start = options.get("start")
        start_accepted = (None if start is None or not problem.is_mip
                          else _start_feasible(problem, start))
        trajectory = out.get("trajectory")
        result = SolveResult(
            status=out["status"], sense=problem.sense, value=out["value"],
            value_type=out["value_type"], bound=out["bound"], x=out["x"],
            duals=out["duals"], runtime=float(out["runtime"]),
            work=out["work"], nodes=out["nodes"], threads=int(out["threads"]),
            call_id=_next_call_id(), tag=tag, start_accepted=start_accepted,
            trajectory=None if trajectory is None else tuple(trajectory))
        entry = {"call_id": result.call_id, "tag": tag,
                 "backend": self.name, "kind": kind,
                 "status": result.status, "raw_status": out["raw_status"],
                 "sense": result.sense, "value": result.value,
                 "value_type": result.value_type, "bound": result.bound,
                 "runtime": result.runtime, "work": result.work,
                 "nodes": result.nodes, "threads": result.threads,
                 "time_limit": time_limit, "variables": problem.n,
                 "rows": problem.A.shape[0],
                 "integers": int(problem.integer.sum()),
                 "start_accepted": start_accepted}
        if trajectory is not None:
            entry["trajectory"] = [list(point) for point in trajectory]
        AUDIT.write(entry)
        return result


def _option(highs, name):
    """Option value; highspy returns either the value or (status, value)."""
    value = highs.getOptionValue(name)
    return value[1] if isinstance(value, tuple) else value


def _record(trajectory, point):
    """Append (runtime, work, bound, value) if bound or value changed."""
    if not trajectory or trajectory[-1][2:] != point[2:]:
        trajectory.append(point)


# HiGHS -----------------------------------------------------------------------

class HighsBackend(_BaseBackend):
    """highspy backend. Maximisation is solved as minimisation of -c."""

    name = "highs"

    def __init__(self, log_file=None):
        import highspy
        self._hs = highspy
        self.version = (f"{highspy.HIGHS_VERSION_MAJOR}."
                        f"{highspy.HIGHS_VERSION_MINOR}."
                        f"{highspy.HIGHS_VERSION_PATCH}")
        self._log_file = None if log_file in (None, "") else os.fspath(
            log_file)
        self._log_handle = None
        self._warm_up()

    def _warm_up(self):
        """Start the HiGHS task scheduler with one thread.

        HiGHS creates its scheduler once per process with the ``threads``
        value of the first run, so this tiny MIP runs before any study
        model."""
        problem = _milp_problem([-1.0, -1.0],
                                LinearConstraint([[1.0, 1.0]], -np.inf, 1.5),
                                1, None, "min")
        self._solve(problem, time_limit=None, tol=1e-9, mip_gap=0.0,
                    mip_gap_abs=1e-9, start=None, best_bd_stop=None,
                    best_obj_stop=None, trajectory=False, log=False)

    def _logger(self, event):
        if self._log_handle is None:
            directory = os.path.dirname(self._log_file)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._log_handle = open(self._log_file, "a", encoding="utf-8")
        self._log_handle.write(event.message)
        self._log_handle.flush()

    def _new(self, *, time_limit, tol, mip_gap, mip_gap_abs, is_mip, log,
             presolve=True):
        h = self._hs.Highs()
        h.setOptionValue("log_to_console", False)
        h.setOptionValue("output_flag", bool(log and self._log_file))
        if log and self._log_file:
            h.cbLogging.subscribe(self._logger)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 0)
        if not presolve:
            h.setOptionValue("presolve", "off")
        if time_limit is not None:
            h.setOptionValue("time_limit", max(float(time_limit), 0.0))
        h.setOptionValue("primal_feasibility_tolerance", tol)
        h.setOptionValue("dual_feasibility_tolerance", tol)
        if is_mip:
            h.setOptionValue("mip_feasibility_tolerance", tol)
            h.setOptionValue("mip_rel_gap", mip_gap)
            h.setOptionValue("mip_abs_gap", mip_gap_abs)
        return h

    def _status(self, model_status):
        S = self._hs.HighsModelStatus
        mapping = {S.kOptimal: "optimal", S.kTimeLimit: "time_limit",
                   S.kInterrupt: "user_stop", S.kObjectiveBound: "user_stop",
                   S.kObjectiveTarget: "user_stop",
                   S.kInfeasible: "infeasible", S.kUnbounded: "unbounded",
                   S.kSolveError: "numeric", S.kUnknown: "numeric",
                   S.kPresolveError: "numeric", S.kPostsolveError: "numeric"}
        interrupt = getattr(S, "kHighsInterrupt", None)
        if interrupt is not None:
            mapping[interrupt] = "user_stop"
        return mapping.get(model_status, "error")

    def _solve(self, problem, *, time_limit, tol, mip_gap, mip_gap_abs, start,
               best_bd_stop, best_obj_stop, trajectory, presolve=True,
               log=True):
        hs = self._hs
        flip = -1.0 if problem.sense == "max" else 1.0
        is_mip = problem.is_mip
        h = self._new(time_limit=time_limit, tol=tol, mip_gap=mip_gap,
                      mip_gap_abs=mip_gap_abs, is_mip=is_mip, log=log,
                      presolve=presolve)

        csc = problem.A.tocsc()
        csc.sort_indices()
        lp = hs.HighsLp()
        lp.num_col_ = problem.n
        lp.num_row_ = problem.A.shape[0]
        lp.col_cost_ = flip * problem.c
        lp.col_lower_ = problem.lower
        lp.col_upper_ = problem.upper
        lp.row_lower_ = problem.row_lower
        lp.row_upper_ = problem.row_upper
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = problem.n
        lp.a_matrix_.num_row_ = problem.A.shape[0]
        lp.a_matrix_.start_ = csc.indptr.astype(np.int32)
        lp.a_matrix_.index_ = csc.indices.astype(np.int32)
        lp.a_matrix_.value_ = csc.data
        if is_mip:
            lp.integrality_ = [hs.HighsVarType.kInteger if flag
                               else hs.HighsVarType.kContinuous
                               for flag in problem.integer]
        h.passModel(lp)

        if is_mip and start is not None:
            known = np.flatnonzero(~np.isnan(start))
            h.setSolution(int(known.size), known.astype(np.int32),
                          start[known])

        points = [] if (trajectory and is_mip) else None
        # Stop values in the internal minimisation form.
        bd_stop = None if best_bd_stop is None else flip * best_bd_stop
        obj_stop = None if best_obj_stop is None else flip * best_obj_stop

        def observe(event):
            out = event.data_out
            bound, value = out.mip_dual_bound, out.mip_primal_bound
            if points is not None:
                _record(points, (float(out.running_time), None,
                                 _finite(flip * bound), _finite(flip * value)))
            if ((bd_stop is not None and bound >= bd_stop)
                    or (obj_stop is not None and value <= obj_stop)):
                event.interrupt()

        def improved(event):
            out = event.data_out
            _record(points, (float(out.running_time), None,
                             _finite(flip * out.mip_dual_bound),
                             _finite(flip * out.objective_function_value)))

        if is_mip and (points is not None or bd_stop is not None
                       or obj_stop is not None):
            h.cbMipInterrupt.subscribe(observe)
            if points is not None:
                h.cbMipImprovingSolution.subscribe(improved)

        h.run()
        model_status = h.getModelStatus()
        status = self._status(model_status)
        info = h.getInfo()
        solution = h.getSolution()
        value = bound = x = duals = None
        value_type = None
        if is_mip:
            if info.primal_solution_status == hs.kSolutionStatusFeasible:
                value = _finite(flip * info.objective_function_value)
                x = np.array(solution.col_value, dtype=float)
                value_type = "incumbent" if value is not None else None
            if status not in ("infeasible", "unbounded", "error"):
                bound = _finite(flip * info.mip_dual_bound)
        elif status == "optimal":
            value = float(flip * info.objective_function_value)
            bound = value
            value_type = "lp_optimum"
            x = np.array(solution.col_value, dtype=float)
            duals = flip * np.array(solution.row_dual,
                                    dtype=float)[:problem.user_rows]
        if points is not None:
            _record(points, (float(h.getRunTime()), None, bound, value))
        ambiguous = model_status == hs.HighsModelStatus.kUnboundedOrInfeasible
        return {"status": status, "raw_status": str(model_status),
                "ambiguous": ambiguous, "value": value, "value_type": value_type, "bound": bound,
                "x": x, "duals": duals, "runtime": h.getRunTime(),
                "work": None,
                "nodes": int(info.mip_node_count) if is_mip else None,
                "threads": _option(h, "threads"),
                "trajectory": points}


# Gurobi ----------------------------------------------------------------------

class GurobiBackend(_BaseBackend):
    """gurobipy backend with one shared ``Env`` (one licence session)."""

    name = "gurobi"

    def __init__(self, log_file=None):
        import gurobipy as gp
        self._gp = gp
        self._GRB = gp.GRB
        self.version = ".".join(str(part) for part in gp.gurobi.version())
        log_file = None if log_file in (None, "") else os.fspath(log_file)
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1 if log_file else 0)
        if log_file:
            env.setParam("LogFile", log_file)
        env.setParam("Threads", 1)
        env.setParam("Seed", 0)
        env.start()
        self.env = env

    def close(self):
        self.env.dispose()

    def _status(self, code):
        GRB = self._GRB
        mapping = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit",
                   GRB.INTERRUPTED: "user_stop",
                   GRB.USER_OBJ_LIMIT: "user_stop",
                   GRB.INFEASIBLE: "infeasible", GRB.UNBOUNDED: "unbounded",
                   GRB.NUMERIC: "numeric", GRB.SUBOPTIMAL: "numeric"}
        return mapping.get(code, "error")

    def _solve(self, problem, *, time_limit, tol, mip_gap, mip_gap_abs, start,
               best_bd_stop, best_obj_stop, trajectory, presolve=True):
        gp, GRB = self._gp, self._GRB
        is_mip = problem.is_mip
        with gp.Model(env=self.env) as m:
            m.Params.Threads = 1
            m.Params.Seed = 0
            if not presolve:
                m.Params.Presolve = 0
            m.Params.FeasibilityTol = tol
            m.Params.OptimalityTol = tol
            if time_limit is not None:
                m.Params.TimeLimit = max(float(time_limit), 0.0)
            if is_mip:
                m.Params.IntFeasTol = tol
                m.Params.MIPGap = mip_gap
                m.Params.MIPGapAbs = mip_gap_abs
                if best_bd_stop is not None:
                    m.Params.BestBdStop = best_bd_stop
                if best_obj_stop is not None:
                    m.Params.BestObjStop = best_obj_stop

            lower = np.where(np.isneginf(problem.lower), -GRB.INFINITY,
                             problem.lower)
            upper = np.where(np.isposinf(problem.upper), GRB.INFINITY,
                             problem.upper)
            vtype = np.where(problem.integer, GRB.INTEGER, GRB.CONTINUOUS)
            x = m.addMVar(problem.n, lb=lower, ub=upper, obj=problem.c,
                          vtype=vtype)
            m.ModelSense = GRB.MINIMIZE if problem.sense == "min" \
                else GRB.MAXIMIZE

            low, up = problem.row_lower, problem.row_upper
            equal = low == up
            blocks = []
            for mask, kind, rhs in (
                    (equal, GRB.EQUAL, low),
                    (~equal & np.isfinite(up), GRB.LESS_EQUAL, up),
                    (~equal & np.isfinite(low), GRB.GREATER_EQUAL, low)):
                rows = np.flatnonzero(mask)
                if rows.size:
                    blocks.append((rows, m.addMConstr(
                        problem.A[rows], x, kind, rhs[rows])))

            if is_mip and start is not None:
                x.Start = np.where(np.isnan(start), GRB.UNDEFINED, start)

            points = [] if (trajectory and is_mip) else None
            if points is not None:
                m.optimize(self._callback(points, problem.sense))
            else:
                m.optimize()

            code = m.Status
            status = self._status(code)
            value = bound = values = duals = None
            value_type = None
            if is_mip:
                if m.SolCount > 0:
                    value = _finite(m.ObjVal)
                    values = np.array(x.X, dtype=float)
                    value_type = "incumbent" if value is not None else None
                if status not in ("infeasible", "unbounded", "error"):
                    try:
                        bound = _finite(m.ObjBound)
                    except gp.GurobiError:
                        bound = None
            elif status == "optimal":
                value = float(m.ObjVal)
                bound = value
                value_type = "lp_optimum"
                values = np.array(x.X, dtype=float)
                pi = np.zeros(problem.A.shape[0])
                for rows, constraints in blocks:
                    pi[rows] += np.asarray(constraints.Pi, dtype=float)
                duals = pi[:problem.user_rows]
            try:
                work = float(m.Work)
            except (AttributeError, gp.GurobiError):
                work = None
            runtime = float(m.Runtime)
            if points is not None:
                _record(points, (runtime, work, bound, value))
            return {"status": status, "raw_status": int(code),
                    "ambiguous": code == GRB.INF_OR_UNBD, "value": value, "value_type": value_type,
                    "bound": bound, "x": values, "duals": duals,
                    "runtime": runtime, "work": work,
                    "nodes": int(m.NodeCount) if is_mip else None,
                    "threads": int(m.Params.Threads), "trajectory": points}

    def _callback(self, points, sense):
        GRB = self._GRB
        work_code = getattr(GRB.Callback, "WORK", None)
        better = min if sense == "min" else max

        def work(model):
            if work_code is None:
                return None
            try:
                return float(model.cbGet(work_code))
            except self._gp.GurobiError:
                return None

        def callback(model, where):
            if where == GRB.Callback.MIP:
                _record(points, (float(model.cbGet(GRB.Callback.RUNTIME)),
                                 work(model),
                                 _finite(model.cbGet(GRB.Callback.MIP_OBJBND)),
                                 _finite(model.cbGet(GRB.Callback.MIP_OBJBST))))
            elif where == GRB.Callback.MIPSOL:
                incumbent = better(model.cbGet(GRB.Callback.MIPSOL_OBJ),
                                   model.cbGet(GRB.Callback.MIPSOL_OBJBST))
                _record(points, (float(model.cbGet(GRB.Callback.RUNTIME)),
                                 work(model),
                                 _finite(model.cbGet(
                                     GRB.Callback.MIPSOL_OBJBND)),
                                 _finite(incumbent)))

        return callback


# Factory ---------------------------------------------------------------------

_BACKENDS = {"gurobi": GurobiBackend, "highs": HighsBackend}
_INSTANCES = {}
_FACTORY_LOCK = threading.Lock()


def get_backend(name: str | None = None) -> Backend:
    """The process-wide backend instance of ``name`` (default: the
    environment variable ``DROSCREEN_BACKEND``, else ``"gurobi"``, as in all runs of the paper)."""
    name = (name or os.environ.get("DROSCREEN_BACKEND") or "gurobi").lower()
    if name not in _BACKENDS:
        raise ValueError(f"unknown backend {name!r}; use one of "
                         f"{sorted(_BACKENDS)}")
    with _FACTORY_LOCK:
        if name not in _INSTANCES:
            _INSTANCES[name] = _BACKENDS[name](
                log_file=os.environ.get("DROSCREEN_SOLVER_LOG"))
        return _INSTANCES[name]
