"""Section "Decomposition of the worst-case cost increase": the table of the paper.

    DEEV(x_hat) - RP(hat P) = VDRS(x_hat) + DVDI + (DDS - RP(hat P))      (Corollary "vdrs-zero")

From the existing runs, without new solves, with droscreen.split: DRP^+ from the reference robust solve, and a
lower bound DDS^- on DDS from the restricted master after the robust solve (test bed, 6-bus) or from the largest
lower bound RP(p_k) of the test rounds (IEEE 118, facility location). The three parts add up to the difference;
the DVDI part is an upper bound on DVDI and the last part a lower bound on DDS - RP(hat P). Instances without
a finite DEEV(x_hat) or without a finished robust solve are left out.
Run from the repository root:  uv run python scripts/decomposition.py
"""
import statistics as st

from droscreen import split
from data import facility_location, liu_instances, rounds_of, testbed, unit_commitment


def rows():
    out = []
    for r in testbed("main"):
        h = "h = 0" if float(r["h_rel"]) == 0 else "h = a/2"
        out.append(("Test bed", h, float(r["RP_hat"]), float(r["DEEV_hat"]), float(r["DRP_ub"]),
                    float(r["DDS_lo"])))
    for system, label in (("ieee118", "Unit commitment, IEEE 118"), ("6bus", "Unit commitment, 6-bus")):
        for r in unit_commitment(system):
            D = float(r["DEEV_hat"])
            dds = float(r["DDS_lo"]) if system == "6bus" else D - rounds_of(r)[-1].U
            out.append((label, "KL" if r["set"] == "KL" else "AVaR", float(r["RP_hat_ub"]), D, float(r["DRP_ub"]),
                        dds))
    screens, snbd = facility_location("screen"), facility_location("snbd")
    for n in liu_instances():
        r, s = screens.get(n), snbd[n]
        if r is None or s["status"] != "optimal" or not rounds_of(r) or r.get("DEEV_hat_hi") in (None, ""):
            continue
        D = float(r["DEEV_hat_hi"])
        out.append(("Facility location", "moments", float(r["RP_hat"]), D, float(s["DRP_ub"]),
                    D - rounds_of(r)[-1].U))
    return out


def main():
    data = rows()
    print("medians; difference in percent of RP(hat P) (range), parts in percent of the difference")
    print(f"{'group':28s} {'setting':8s} {'n':>4s} {'difference':>22s} {'VDRS':>6s} {'DVDI<=':>7s} {'DDS-RP>=':>9s}"
          f"  VDRS in percent of RP(hat P)")
    keys = []
    for g, s, *_ in data:
        if (g, s) not in keys:
            keys.append((g, s))
    for g, s in keys:
        sp = [(rp, split(D, rp, R, S)) for gg, ss, rp, D, R, S in data if (gg, ss) == (g, s)]
        diff = [100 * x.total / abs(rp) for rp, x in sp]
        sh = [x.shares() for _, x in sp]
        v_rp = st.median(100 * x.VDRS / abs(rp) for rp, x in sp)
        print(f"{g:28s} {s:8s} {len(sp):4d} {st.median(diff):8.2f} ({min(diff):.2f}-{max(diff):.1f})"
              f" {st.median(a for a, _, _ in sh):6.1f} {st.median(b for _, b, _ in sh):7.2f}"
              f" {st.median(c for _, _, c in sh):9.1f}  {v_rp:.2f}")
    worst = max(100 * split(D, rp, R, S).total / abs(rp) for g, _, rp, D, R, S in data if g == "Facility location")
    print(f"facility location: worst-case cost of the mean-value design up to {1 + worst / 100:.1f} times RP(hat P)")


if __name__ == "__main__":
    main()
