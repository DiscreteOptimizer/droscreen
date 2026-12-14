"""Loaders and decisions for the raw results in results/ (shared by the analysis scripts).

Layout (one CSV row per run; columns are described in results/README.md):
  results/testbed/main               320 runs of droscreen.testbed.pipeline (tests, robust solve, DDS bounds)
  results/testbed/round0             the same 320 runs with --round0 (ordered-cost round under p_bar)
  results/testbed/ordered            ordered-cost test alone (droscreen.testbed.ordered)
  results/unit_commitment/ieee118    162 runs of external/azema/screen_uc.jl on IEEE 118
  results/unit_commitment/6bus       162 runs on the IEEE 6-bus system with DDS bounds
  results/facility_location/main     tests (screen_*) and S-NBD reruns (snbd_*) for Liu et al.
  results/facility_location/sec61    DDS bound and enumeration for the Section 6.1 instance

Tolerance delta = rel |RP(hat P)| with rel in RELS. The decision rule is droscreen.decide.
"""
from __future__ import annotations

import csv
import glob
import math
import os
from pathlib import Path

from droscreen import IMPROVE, OPEN, REPLACE, RETAIN, Round, decide

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RELS = (0.01, 0.001)
LIMIT = 3600.0                   # limit of each robust solve and of the tests, seconds
INF = math.inf
DECIDED = (RETAIN, REPLACE)
__all__ = ["IMPROVE", "OPEN", "REPLACE", "RETAIN"]


def read(folder, pattern="*.csv"):
    """All rows of the CSV files in a folder (one row per file in this study)."""
    out = []
    for f in sorted(glob.glob(str(Path(folder) / pattern))):
        with open(f) as fh:
            out += list(csv.DictReader(fh))
    return out


def rounds_of(r, max_rounds=None) -> list[Round]:
    """The rounds U_k, L_k, Gap_k recorded in a row."""
    out, k = [], 1
    while r.get(f"U{k}") not in (None, "") and (max_rounds is None or k <= max_rounds):
        out.append(Round(U=float(r[f"U{k}"]), L=float(r[f"L{k}"]), Gap=float(r[f"Gap{k}"])))
        k += 1
    return out


def nominal(r) -> float:
    """|RP(hat P)| of a row (unit commitment: the upper bound of the nominal Benders solve)."""
    return abs(float(r["RP_hat_ub"] if "RP_hat_ub" in r else r["RP_hat"]))


def decision(r, rel):
    """(kind, round) of the tests at delta = rel |RP(hat P)|."""
    return decide(rounds_of(r), rel * nominal(r))


def test_time(r, k) -> float:
    """Worst-case evaluation of x_hat plus the rounds up to round k (seconds)."""
    return float(r["t_eval"]) + float(r[f"t{k}"])


# ---------------------------------------------------------------- groups

def key_testbed(r):
    return (r["template"], int(r["path"]), int(r["N"]), float(r["h_rel"]))


def testbed(folder="main"):
    return read(RESULTS / "testbed" / folder)


def unit_commitment(system="ieee118"):
    return read(RESULTS / "unit_commitment" / system)


def facility_location(prefix):
    """{instance: row} of screen_* (tests) or snbd_* (S-NBD) files; a file with suffix _NumericFocus3 is the
    documented fallback run and replaces the default run of the same instance."""
    out = {}
    for f in sorted(glob.glob(str(RESULTS / "facility_location" / "main" / f"{prefix}_*.csv"))):
        base = os.path.basename(f)[len(prefix) + 1:-4]
        nf = base.endswith("_NumericFocus3")
        inst = base.replace("_NumericFocus3", "")
        with open(f) as fh:
            r = next(csv.DictReader(fh))
        r["_nf"] = nf
        if inst not in out or nf:
            out[inst] = r
    return out


def liu_instances():
    """The 26 instances: Section 6.1 with one and four states, and the 24 instances of the authors' grid."""
    names = ["sec61_K1", "sec61_K4"]
    for i in (10, 20):
        for j in (10, 20, 30, 50):
            for k in (1, 3, 5):
                names.append(f"ap_I{i}_J{j}_K{k}")
    return names


def sgm(xs, shift=10.0, cap=LIMIT):
    """Shifted geometric mean; values above the limit (unsolved) count with the limit."""
    xs = [min(x, cap) for x in xs]
    return math.exp(sum(math.log(x + shift) for x in xs) / len(xs)) - shift


# ---------------------------------------------------------------- timing records

def records():
    """One record per instance and tolerance with the times of Section "Computation time":
      pipe  nominal solve + tests (+ robust solve to delta if the tests do not decide); test bed without
            holding cost: the run with the ordered-cost round 0 (decided by round 0: its time alone)
      dro   time until the robust solve reaches delta (INF if not within the limit)
      saa   time of the nominal solve; decided: the tests decide (retain or replace).
    Test bed records also carry pipe_std, dro_std, saa_std: the same instance in the run without round 0."""
    out = []
    r0 = {key_testbed(r): r for r in testbed("round0") if float(r["h_rel"]) == 0}
    for main_row in testbed("main"):
        r = main_row
        if float(r["h_rel"]) == 0 and key_testbed(r) in r0:
            r = r0[key_testbed(r)]
        for rel in RELS:
            kind_std, k_std = decision(main_row, rel)     # the same instance without round 0
            t_std = float(main_row["t_dro_gap1" if rel == 0.01 else "t_dro_gap01"])
            pipe_std = float(main_row["t_saa"]) + test_time(main_row, k_std) + \
                (0.0 if kind_std in DECIDED else (t_std if math.isfinite(t_std) else INF))
            kind, k = decision(r, rel)
            t = test_time(r, k)
            tdelta = float(r["t_dro_gap1" if rel == 0.01 else "t_dro_gap01"])
            dro = INF if not math.isfinite(tdelta) else tdelta
            decided = kind in DECIDED
            if r.get("round0") not in (None, ""):
                if float(r["Gap0"]) <= rel * nominal(r):
                    pipe, decided = float(r["t_r0"]), True
                else:
                    pipe = float(r["t_r0"]) + float(r["t_saa"]) + t + (0.0 if decided else dro)
            else:
                pipe = float(r["t_saa"]) + t + (0.0 if decided else dro)
            out.append(dict(group="Test bed", rel=rel, saa=float(r["t_saa"]), pipe=pipe, dro=dro,
                            decided=decided, h=float(r["h_rel"]), row=r, pipe_std=pipe_std,
                            dro_std=float(main_row["t_dro_gap1" if rel == 0.01 else "t_dro_gap01"]),
                            saa_std=float(main_row["t_saa"])))
    for r in unit_commitment("ieee118"):
        for rel in RELS:
            kind, k = decision(r, rel)
            dro = float(r["t_dro_gap1" if rel == 0.01 else "t_dro_gap01"])
            decided = kind in DECIDED
            pipe = float(r["t_saa"]) + test_time(r, k) + (0.0 if decided else dro)
            out.append(dict(group="Unit commitment", rel=rel, saa=float(r["t_saa"]), pipe=pipe, dro=dro,
                            decided=decided, row=r))
    screens, snbd = facility_location("screen"), facility_location("snbd")
    for name in liu_instances():
        s, r = snbd[name], screens.get(name)
        for rel, tag in zip(RELS, ("1", "01")):
            dro = float(s[f"w_gap{tag}"])
            if r is None:        # killed by the job limit of 4 h without a row: undecided, counted with the limit
                saa, pipe, decided = 0.0, LIMIT + dro, False
            elif not rounds_of(r):          # stopped by the overall limit before round 1
                saa, decided = float(r["t_saa"]), False
                pipe = float(r["t_total"]) + dro
            else:
                kind, k = decision(r, rel)
                decided = kind in DECIDED
                saa = float(r["t_saa"])
                pipe = saa + test_time(r, k) + (0.0 if decided else dro)
            out.append(dict(group="Facility location", rel=rel, saa=saa, pipe=pipe, dro=dro, decided=decided,
                            name=name, row=r))
    for x in out:
        x["win"] = x["pipe"] < x["dro"]
    return out
