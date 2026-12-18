"""make-plots.py - accuracy and time figures from results/benchmark_comparison.csv
(run compare-benchmark.py first).  Writes PNGs to results/plots/.

    .venv/bin/python make-plots.py
"""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "plots"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {  # reference palette slots 1-3; kissing variants are context, in gray
    "simple-HDC": ("Simple HDC", "#257de0", "-", "o"),
    "scalable-HDC": ("Scalable HDC", "#f47230", "-", "s"),
    "fugal": ("FUGAL", "#00b894", "-", "D"),
    # FUGAL-derived kissing variants and the classic baselines: gray context, told apart by marker + dash
    "dense-chunked": ("dense-chunked", "#8c8c8c", "--", "v"),
    "dense-chunked-fast": ("dense-chunked-fast", "#8c8c8c", ":", "^"),
    "kissing-fast": ("kissing-fast", "#b3b3b3", "--", "<"),
    "dense-LA": ("dense-LA", "#b3b3b3", ":", ">"),
    "REGAL-hungarian": ("REGAL (Hungarian)", "#4d4d4d", "none", "X"),
    "IsoRank-hungarian": ("IsoRank (Hungarian)", "#4d4d4d", "none", "P"),
}
ALL = list(SERIES)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False})

rows = list(csv.DictReader((ROOT / "results" / "benchmark_comparison.csv").open()))
cases = defaultdict(dict)   # (dataset, noise) -> {algo: (acc, time)}
n_of = {}
for r in rows:
    if not r["dataset"].startswith("fw-"):
        continue   # framework-noise sets only: same noise model everywhere
    a = r["algorithm"]
    if a not in SERIES:
        continue
    cases[(r["dataset"], int(r["target"]))][a] = (float(r["accuracy"]), float(r["time_s"]))
    n_of[r["dataset"]] = int(r["n"])
datasets = sorted(n_of, key=n_of.get)
OUT.mkdir(parents=True, exist_ok=True)


def legend(fig, algos):
    hs = [plt.Line2D([], [], color=SERIES[a][1], ls=SERIES[a][2], marker=SERIES[a][3]) for a in algos]
    fig.legend(hs, [SERIES[a][0] for a in algos], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.985))


def grid(names, algos, ncols, fname, title):
    nrows = -(-len(names) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.4 * nrows + 0.8), sharex=True, sharey=True)
    axs = axs.ravel()
    for ax, d in zip(axs, names):
        for a in algos:
            pts = sorted((t, c[a][0]) for (dd, t), c in cases.items() if dd == d and a in c)
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=SERIES[a][1], ls=SERIES[a][2], marker=SERIES[a][3],
                        mec="white", mew=1, ms=7 if len(pts) == 1 else 5)
        ax.set_title(f"{d.removeprefix('fw-')}  (n={n_of[d]:,})", fontsize=9, loc="left")
        ax.set_ylim(-0.03, 1.03); ax.set_xticks([5, 10, 15, 20, 25])
    for ax in axs[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("edges removed (%)", color=TEXT2, fontsize=9); fig.supylabel("accuracy", color=TEXT2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", y=1.03, color=TEXT, fontsize=11)
    legend(fig, algos)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / fname, dpi=160, bbox_inches="tight"); plt.close(fig)


small = [d for d in datasets if n_of[d] < 20_000]
big = [d for d in datasets if n_of[d] >= 20_000]
grid(small, [a for a in ALL if "REGAL" not in a and "Iso" not in a], 3, "1_accuracy_small.png",
     "Accuracy vs noise, small graphs (n < 10k)")
grid(big, ALL, 4, "2_accuracy_medium_large.png",
     "Accuracy vs noise, medium and large graphs (FUGAL, kissing variants: 15% on medium only; REGAL, IsoRank: condmat 15% only)")

# 3. simple HDC vs FUGAL, one point per (dataset, noise)
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=":")
for (d, t), c in cases.items():
    if "fugal" in c and "simple-HDC" in c:
        ax.scatter(c["fugal"][0], c["simple-HDC"][0], s=10 + 2.2 * t, color=SERIES["simple-HDC"][1],
                   edgecolor="white", lw=1, alpha=0.85, zorder=3)
both = [(c["fugal"][0], c["simple-HDC"][0]) for c in cases.values() if "fugal" in c and "simple-HDC" in c]
above = sum(s > f for f, s in both); below = sum(s < f for f, s in both)
ax.text(0.03, 0.97, f"simple HDC better: {above}", transform=ax.transAxes, va="top", color=TEXT)
ax.text(0.97, 0.03, f"FUGAL better: {below}", transform=ax.transAxes, ha="right", color=TEXT)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
ax.set_xlabel("FUGAL accuracy"); ax.set_ylabel("simple HDC accuracy")
ax.set_title("Simple HDC vs FUGAL, every shared case\n(dot size = noise level 5-25%)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "3_simple_vs_fugal.png", dpi=160); plt.close(fig)

# 4. time vs graph size (median over noise levels), log-log
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for a in ALL:
    pts = []
    for d in datasets:
        ts = [c[a][1] for (dd, _), c in cases.items() if dd == d and a in c]
        if ts:
            pts.append((n_of[d], st.median(ts)))
    x, y = zip(*sorted(pts))
    ax.plot(x, y, color=SERIES[a][1], ls=SERIES[a][2], marker=SERIES[a][3], mec="white", mew=1, ms=6,
            label=SERIES[a][0])
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("nodes n (log)"); ax.set_ylabel("wall time per run, s (log, median over noise levels)")
for s, lab in [(1, "1 s"), (60, "1 min"), (3600, "1 h")]:
    ax.axhline(s, color=TEXT2, lw=0.6, ls=":"); ax.text(ax.get_xlim()[0] * 1.05, s * 1.15, lab, color=TEXT2, fontsize=8)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("Run time vs graph size (FUGAL: remote CPU; kissing: GPU; HDC: laptop CPU)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "4_time_vs_n.png", dpi=160); plt.close(fig)
# 5. every method on the one case all of them ran: condmat, 15% edges removed (two charts, no dual axis)
allrows = {r["algorithm"]: r for r in rows if r["dataset"] == "fw-condmat" and r["target"] == "15"}
names = sorted(allrows, key=lambda a: float(allrows[a]["accuracy"]))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
y = range(len(names))
col = [SERIES.get(a, ("", "#8c8c8c"))[1] if a in ("simple-HDC", "scalable-HDC", "fugal") else "#8c8c8c" for a in names]
acc = [float(allrows[a]["accuracy"]) for a in names]; tim = [float(allrows[a]["time_s"]) for a in names]
a1.barh(y, acc, color=col, height=0.7); a2.barh(y, tim, color=col, height=0.7)
for i, (v, t) in enumerate(zip(acc, tim)):
    a1.text(v + 0.01, i, f"{v:.3f}", va="center", color=TEXT, fontsize=8)
    a2.text(t * 1.15, i, f"{t:,.0f} s" if t >= 10 else f"{t:.1f} s", va="center", color=TEXT, fontsize=8)
a1.set_yticks(list(y), names); a1.set_xlim(0, 0.9); a1.set_xlabel("accuracy"); a1.grid(axis="y", visible=False)
a2.set_xscale("log"); a2.set_xlim(0.3, 3e5); a2.set_xlabel("wall time, s (log)"); a2.grid(axis="y", visible=False)
a1.set_title("Accuracy", loc="left", fontsize=10); a2.set_title("Time per run", loc="left", fontsize=10)
fig.suptitle("All methods on condmat (n=21,363), 15% of edges removed", x=0.01, ha="left", color=TEXT, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "5_all_methods_condmat15.png", dpi=160); plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
