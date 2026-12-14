"""Section "Computation time": counts, shifted geometric means (table), time ratios, and the two figures.

Prints the numbers of the section and writes figures/time_scatter.pdf and figures/time_profiles.pdf
(the scatter plot and the performance profiles of the paper).
Run from the repository root:  uv run --extra analysis python scripts/timing.py
"""
import math
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from data import INF, LIMIT, RELS, ROOT, records, sgm  # noqa: E402

FIG = ROOT / "figures"
GROUPS = ("Test bed", "Unit commitment", "Facility location")
BLUE, ORANGE, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
LO, HI = 0.3, 2.4 * LIMIT
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})


def table(recs):
    print("Shifted geometric means [s], shift 10 s (unsolved within the limit in brackets)")
    print(f"{'group':18s} {'n':>4s} | delta 1 %: tests, robust | delta 0.1 %: tests, robust | tests faster")
    for g in GROUPS:
        cells, wins, n = [], [], 0
        for rel in RELS:
            L = [x for x in recs if x["group"] == g and x["rel"] == rel]
            n = len(L)
            for k in ("pipe", "dro"):
                v = [x[k] for x in L]
                u = sum(not math.isfinite(t) or t >= LIMIT for t in v) if k == "dro" else \
                    sum(not math.isfinite(t) for t in v)
                cells.append(f"{sgm(v):7.1f}" + (f" ({u})" if u else ""))
            wins.append(sum(x["win"] for x in L))
        print(f"{g:18s} {n:4d} | {cells[0]:>10s} {cells[1]:>12s} | {cells[2]:>12s} {cells[3]:>12s} | "
              f"{wins[0]} / {wins[1]}")


def testbed_details(recs):
    for h, label in ((0.0, "without holding cost (round under p_bar)"), (0.5, "with holding cost")):
        for rel in RELS:
            L = [x for x in recs if x["group"] == "Test bed" and x["rel"] == rel and x["h"] == h]
            line = (f"test bed {label}, delta {100 * rel:g} %: n {len(L)}, tests faster on "
                    f"{sum(x['win'] for x in L)}, SGM tests {sgm([x['pipe'] for x in L]):.1f}, "
                    f"robust {sgm([x['dro'] for x in L]):.1f}")
            if h > 0:
                line += (f"; medians robust/nominal {st.median(x['dro'] / x['saa'] for x in L):.1f}, "
                         f"(nominal + tests)/nominal {st.median(x['pipe'] / x['saa'] for x in L):.1f}")
            print(line)


def ratio_classes(recs):
    """Share of runs (all groups, both tolerances) in which the tests are faster, by the ratio of the robust
    solve (capped at the limit) to the nominal solve, for three sets of runs:
      paper pipeline      all runs, test bed without holding cost with the round under p_bar;
      with nominal solve  the runs whose tests start with the nominal solve (test bed h = 0 left out);
      without round 0     all runs, test bed without holding cost with the tests that start with the
                          nominal solve (run without round 0)."""
    def classes(L, name):
        cells = []
        for lo, hi in ((0, 1), (1, 2), (3, 5)):
            sub = [(w, d / s) for w, d, s in L if s > 0]
            sub = [w for w, q in sub if (lo <= q < hi if hi == 1 else lo <= q <= hi)]
            cells.append(f"{100 * sum(sub) / len(sub):3.0f} % of {len(sub):3d}")
        print(f"{name:20s} below 1: {cells[0]} | 1 to 2: {cells[1]} | 3 to 5: {cells[2]}")

    cap = lambda t: min(t, LIMIT)  # noqa: E731
    print("tests faster, by robust solve / nominal solve:")
    classes([(x["win"], cap(x["dro"]), x["saa"]) for x in recs], "paper pipeline")
    classes([(x["win"], cap(x["dro"]), x["saa"]) for x in recs
             if not (x["group"] == "Test bed" and x["h"] == 0)], "with nominal solve")
    classes([(x["pipe_std"] < x["dro_std"], cap(x["dro_std"]), x["saa_std"]) if x["group"] == "Test bed"
             else (x["win"], cap(x["dro"]), x["saa"]) for x in recs], "without round 0")


def log_axes(ax):
    ax.plot([LO, HI], [LO, HI], color=INK2, lw=0.6)
    ax.axvline(2 * LIMIT, color=GRID, lw=1.0, zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LO, HI); ax.set_ylim(LO, HI)
    ax.set_xticks([1, 10, 100, 1000]); ax.set_yticks([1, 10, 100, 1000])
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def profile(ax, lst, tau_max=100):
    best = [min(x["pipe"], x["dro"]) for x in lst]
    taus = np.logspace(0, math.log10(tau_max), 400)
    for k, col, lab in (("pipe", BLUE, "Nominal solve + tests"), ("dro", ORANGE, "Robust solve")):
        ratios = np.array([x[k] / b if b < INF and x[k] < INF else INF for x, b in zip(lst, best)])
        ax.step(taus, [(ratios <= t).sum() / len(lst) for t in taus], where="post", color=col, lw=1.4, label=lab)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlim(1, tau_max)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def figures(recs):
    FIG.mkdir(exist_ok=True)
    clip = lambda t: min(t, 2 * LIMIT)  # noqa: E731
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(6.6, 4.4), layout="constrained")
    for j, g in enumerate(GROUPS):
        for i, rel in enumerate(RELS):
            ax = axes[i, j]
            lst = [x for x in recs if x["rel"] == rel and x["group"] == g]
            log_axes(ax)
            for dec, col, lab in ((True, BLUE, "decided by the tests"), (False, ORANGE, "robust solve needed")):
                sub = [x for x in lst if x["decided"] == dec]
                ax.scatter([clip(x["dro"]) for x in sub], [clip(x["pipe"]) for x in sub], s=6, color=col,
                           edgecolor="white", linewidth=0.25, label=lab)
            ax.set_title((g + "\n" if i == 0 else "") + f"tests faster on {sum(x['win'] for x in lst)} of {len(lst)}",
                         fontweight="bold" if i == 0 else "normal", loc="left")
            if j == 0:
                ax.set_ylabel(f"$\\delta$ = {100 * rel:g} %\nnominal + tests [s]")
            if i == 1:
                ax.set_xlabel("robust solve to $\\delta$ [s]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(FIG / "time_scatter.pdf"); fig.savefig(FIG / "time_scatter.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(GROUPS), figsize=(6.6, 3.6), layout="constrained", sharey=True)
    for j, g in enumerate(GROUPS):
        for i, rel in enumerate(RELS):
            lst = [x for x in recs if x["rel"] == rel and x["group"] == g]
            ax = axes[i, j]
            profile(ax, lst)
            if i == 0:
                ax.set_title(f"{g}\n(n = {len(lst)})", loc="left")
            if j == 0:
                ax.set_ylabel(f"$\\delta$ = {100 * rel:g} %\nfraction of instances")
            if i == 1:
                ax.set_xlabel("ratio to faster method")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(FIG / "time_profiles.pdf"); fig.savefig(FIG / "time_profiles.png", dpi=220)
    plt.close(fig)


def main():
    recs = records()
    table(recs)
    print()
    testbed_details(recs)
    print()
    ratio_classes(recs)
    figures(recs)
    print(f"\nfigures written to {FIG}")


if __name__ == "__main__":
    main()
