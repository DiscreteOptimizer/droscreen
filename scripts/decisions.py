"""Section "Decisions of the tests": decisions per group, their consistency with the reference robust solve,
the bounds on DVDI, and the ordered-cost round on the test bed.

Consistency with the reference solve (DRP in [DRP_lb, DRP_ub]): retain needs VDRS(x_hat)^- <= delta,
replace needs DEEV(best candidate) - DRP_ub <= delta, improve needs VDRS(x_hat)^+ > delta.
Run from the repository root:  uv run python scripts/decisions.py
"""
import collections
import statistics as st

from data import (IMPROVE, REPLACE, RETAIN, RELS, decision, facility_location, liu_instances, nominal,
                  rounds_of, testbed, unit_commitment)

CLASS = {"T1": "1: linear, continuous", "T2": "2: three-piece, continuous", "T3": "3: linear, modular",
         "T4": "4: three-piece, modular"}


def consistent(r, rel, drp_ub, vdrs_lo, vdrs_hi):
    kind, k = decision(r, rel)
    d = rel * nominal(r)
    if kind == RETAIN:
        return vdrs_lo <= d
    if kind == REPLACE:
        return float(r["DEEV_hat"]) - float(r[f"L{k}"]) - drp_ub <= d
    if kind == IMPROVE:
        return vdrs_hi > d
    return True


def counts(rows, rel):
    c = collections.Counter(decision(r, rel)[0] for r in rows)
    return f"{c['retain']}/{c['replace']}/{c['improve']}/{c['open']}"


def pct(x, r):
    return 100.0 * x / nominal(r)


def section_testbed():
    rows = testbed("main")
    print(f"=== Test bed: {len(rows)} runs (decisions retain/replace/improve/open)")
    bad = 0
    for rel in RELS:
        bad += sum(not consistent(r, rel, float(r["DRP_ub"]), float(r["VDRS_hat_lo"]), float(r["VDRS_hat_hi"]))
                   for r in rows)
        print(f" delta {100 * rel:g} %: {counts(rows, rel)}")
    print(f" decisions inconsistent with the reference solve: {bad}")
    print(f" {'class':28s} {'h':>4s} {'1 %':>10s} {'0.1 %':>10s}  DVDI^- > 0.01 % (max)")
    for t in sorted(CLASS):
        for h in (0.0, 0.5):
            g = [r for r in rows if r["template"] == t and float(r["h_rel"]) == h]
            pos = [pct(float(r["DVDI_lo"]), r) for r in g if pct(float(r["DVDI_lo"]), r) > 0.01]
            print(f" {CLASS[t]:28s} {h:4g} {counts(g, 0.01):>10s} {counts(g, 0.001):>10s}  {len(pos)}"
                  + (f" ({max(pos):.2f})" if pos else ""))
    mod = [r for r in rows if r["template"] in ("T3", "T4") and float(r["h_rel"]) > 0]
    pos = [pct(float(r["DVDI_lo"]), r) for r in mod if pct(float(r["DVDI_lo"]), r) > 0.01]
    others = [r for r in rows if pct(float(r["DVDI_lo"]), r) <= 0.01]
    print(f" modular, h > 0: DVDI^- > 0.01 % in {len(pos)} of {len(mod)}, median {st.median(pos):.2f}, "
          f"max {max(pos):.2f} percent; other runs: DVDI^+ at most {max(pct(float(r['DVDI_hi']), r) for r in others):.3f}")
    for N in sorted({int(r["N"]) for r in rows}):
        v = [pct(float(r["VDRS_hat_lo"]), r) for r in rows if int(r["N"]) == N]
        print(f"   N {N:4d}: VDRS(x_hat) median {st.median(v):.2f} percent, retain at 1 %: "
              f"{sum(decision(r, 0.01)[0] == RETAIN for r in rows if int(r['N']) == N)}")


def section_round0():
    main = {(r["template"], r["path"], r["N"], float(r["h_rel"])): r for r in testbed("main")}
    r0 = [r for r in testbed("round0")]
    print("\n=== Test bed, round under p_bar (runs with --round0)")
    for h in (0.0, 0.5):
        H = [r for r in r0 if float(r["h_rel"]) == h]
        w = [pct(float(r["upper_zeta"]) - float(r["RP_bar_lb"]), r) for r in H]
        e = [pct(float(r["Gap0"]), r) for r in H]
        line = f" h = {h:g}: {len(H)} runs; width from zeta median {st.median(w):.2f}, max {max(w):.2f}; exact max {max(e):.2f}"
        for rel in RELS:
            dec = [r for r in H if float(r["Gap0"]) <= rel * nominal(r)]
            bad = sum(float(r["DEEV_bar"]) - float(main[(r["template"], r["path"], r["N"], h)]["DRP_lb"])
                      > rel * nominal(r) + 1e-9 for r in dec)
            line += f"; decided at {100 * rel:g} %: {len(dec)} (inconsistent {bad})"
        print(line)


def section_ordered():
    rows = testbed("ordered")
    print("\n=== Ordered-cost test alone (results/testbed/ordered)")
    for h in (0.0, 0.5):
        H = [r for r in rows if float(r["h_rel"]) == h]
        w = [100 * (float(r["upper_zeta"]) - float(r["RP_bar_lb"])) / abs(float(r["RP_bar"])) for r in H]
        print(f" h = {h:g}: {len(H)} runs, width from zeta in percent of RP(p_bar): median {st.median(w):.2f}")


def section_uc():
    rows = unit_commitment("ieee118")
    print(f"\n=== Unit commitment, IEEE 118: {len(rows)} instances")
    bad = 0
    for rel in RELS:
        for s in ("KL", "AVAR"):
            g = [r for r in rows if r["set"] == s]
            print(f" delta {100 * rel:g} %, {s}: {counts(g, rel)}")
        bad += sum(not consistent(r, rel, min(float(r["DRP_ub"]), float(r["DEEV_xR"])), float(r["VDRS_hat_lo"]),
                                  float(r["VDRS_hat_hi"])) for r in rows)
    print(f" decisions inconsistent with the reference solve: {bad}")
    for s in ("KL", "AVAR"):
        for f in sorted({float(r["force"]) for r in rows}):
            v = [pct(float(r["VDRS_hat_lo"]), r) for r in rows if r["set"] == s and float(r["force"]) == f]
            print(f"   {s:4s} error scale {f:g}: VDRS(x_hat) median {st.median(v):.3f}, max {max(v):.2f} percent")
    rows6 = unit_commitment("6bus")
    lo = [(r, pct(float(r["DVDI_lo"]), r)) for r in rows6]
    hi = [(r, pct(float(r["DVDI_hi"]), r)) for r in rows6]
    pos = [(r, v) for r, v in lo if v > 0.01]
    print(f"\n=== Unit commitment, 6-bus: {len(rows6)} instances; DVDI^- > 0.01 %: {len(pos)} "
          f"({sum(r['set'] == 'AVAR' for r, _ in pos)} AVaR, {sum(r['set'] == 'KL' for r, _ in pos)} KL), "
          f"from {min(v for _, v in pos):.3f} to {max(v for _, v in pos):.3f} percent")
    print(f"   DVDI^+: median {st.median(v for _, v in hi):.3f}, KL max {max(v for r, v in hi if r['set'] == 'KL'):.3f}, "
          f"AVaR above 0.15: {sum(v > 0.15 for r, v in hi if r['set'] == 'AVAR')}, max {max(v for _, v in hi):.2f} percent")


def section_liu():
    screens, snbd = facility_location("screen"), facility_location("snbd")
    print("\n=== Facility location (Liu et al.)")
    grid = [n for n in liu_instances() if n.startswith("ap_")]
    done = [n for n in grid if n in screens and rounds_of(screens[n])]
    vd = [100 * float(screens[n]["L1"]) / abs(float(screens[n]["RP_hat"])) for n in done]
    print(f" worst-case evaluation of x_hat finished: {len(done)} of {len(grid)}; VDRS(x_hat) >= {min(vd):.1f} percent")
    for rel in RELS:
        c = collections.Counter(decision(screens[n], rel)[0] for n in done)
        print(f" delta {100 * rel:g} %, these {len(done)} instances: {dict(c)}")
    opt = [n for n in done if snbd[n]["status"] == "optimal"]
    cand, lbs = [], []
    for n in opt:
        r, s = screens[n], snbd[n]
        k = rounds_of(r)
        best = float(r["DEEV_hat_hi"]) - k[-1].L
        lb = float(r["DEEV_hat_hi"]) - k[-1].U
        drp = float(s["DRP_ub"])
        cand.append(100 * (best - drp) / drp)
        lbs.append(100 * (drp - lb) / drp)
    print(f" S-NBD optimal on {len(opt)}: best candidate within {max(cand):.4f} percent of DRP, "
          f"largest RP(p_k) within {max(lbs):.4f} percent")
    r = screens["sec61_K1"]
    k = rounds_of(r)
    print(f" Section 6.1 (K = 1): L = VDRS(x_hat) = {100 * k[0].L / abs(float(r['RP_hat'])):.1f} percent, "
          f"Gap after {len(k)} rounds {100 * k[-1].Gap / abs(float(r['RP_hat'])):.2f} percent; decisions "
          f"{decision(r, 0.01)[0]} (1 %), {decision(r, 0.001)[0]} (0.1 %)")


if __name__ == "__main__":
    section_testbed()
    section_round0()
    section_ordered()
    section_uc()
    section_liu()
