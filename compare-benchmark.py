"""compare-benchmark.py

Merges every result table into one comparison:
  results-protocol/results.csv   FUGAL + kissing variants, benchmark protocol (fw-* datasets)
  results/results.csv            FUGAL + kissing variants on the real-noise datasets
  results/scalable_hdc.csv       simple-HDC, scalable-HDC, REGAL, IsoRank
and writes results/benchmark_comparison.md (tables per size class) and
results/benchmark_comparison.csv (one row per algorithm, dataset, target).
If a (algorithm, dataset, target) appears more than once, the last row wins.

    .venv/bin/python compare-benchmark.py
"""
import csv, json, math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = [ROOT / "results-protocol" / "results.csv", ROOT / "results" / "results.csv", ROOT / "results" / "scalable_hdc.csv"]
OUT_MD = ROOT / "results" / "benchmark_comparison.md"
OUT_CSV = ROOT / "results" / "benchmark_comparison.csv"
ORDER = ["simple-HDC", "scalable-HDC", "fugal", "dense-chunked", "dense-chunked-fast", "kissing-fast", "dense-LA",
         "REGAL-top1", "REGAL-hungarian", "IsoRank-top1", "IsoRank-hungarian"]
SHORT = {"simple-HDC": "simple", "scalable-HDC": "scalable", "fugal": "FUGAL", "dense-chunked": "d-chunk",
         "dense-chunked-fast": "d-chunk-f", "kissing-fast": "kiss-f", "dense-LA": "d-LA",
         "REGAL-top1": "REGAL-1", "REGAL-hungarian": "REGAL-H", "IsoRank-top1": "Iso-1", "IsoRank-hungarian": "Iso-H"}


def tkey(t):
    return (0, int(t)) if t.isdigit() else (1, t)


def load():
    res = {}
    for f in SOURCES:
        if not f.exists():
            continue
        for r in csv.DictReader(f.open()):
            if not r.get("accuracy"):
                continue
            res[(r["algorithm"], r["dataset"], r["target"])] = dict(
                n=int(r["n"]), acc=float(r["accuracy"]), time=float(r["time_s"]) if r["time_s"] else math.nan,
                rss=float(r["peak_rss_mb"]) if r.get("peak_rss_mb") else math.nan, device=r.get("device", ""),
                source=f.relative_to(ROOT).as_posix())
    return res


def size_class(ds, n):
    if not ds.startswith("fw-"):
        return "real noise"
    return "small (n < 10k)" if n < 10_000 else "medium (20k-30k)" if n <= 30_000 else "large (> 50k)"


def fmt_t(s):
    return "" if math.isnan(s) else f"{s:.2g}s" if s < 10 else f"{s:.0f}s"


def main():
    res = load()
    cases = defaultdict(dict)                         # (dataset, target) -> {algo: row}
    for (a, d, t), r in res.items():
        cases[(d, t)][a] = r
    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["size_class", "dataset", "target", "algorithm", "n", "accuracy", "time_s", "peak_rss_mb", "device", "rank", "source"])
        for (d, t), algs in sorted(cases.items(), key=lambda kv: (kv[0][0], tkey(kv[0][1]))):
            ranked = sorted(algs, key=lambda a: -algs[a]["acc"])
            for a in ranked:
                r = algs[a]
                w.writerow([size_class(d, r["n"]), d, t, a, r["n"], r["acc"], r["time"], r["rss"], r["device"],
                            1 + sum(algs[b]["acc"] > r["acc"] for b in algs), r["source"]])

    groups = defaultdict(list)
    for (d, t), algs in cases.items():
        n = next(iter(algs.values()))["n"]
        groups[size_class(d, n)].append((d, t, n, algs))
    L = ["# Benchmark: simple-HDC vs scalable-HDC vs FUGAL and baselines", "",
         "Accuracy = fraction of all n nodes mapped to their true partner (run-tests.py metric). "
         "Bold = best in the row. Time in seconds (wall time of the algorithm call). "
         "FUGAL / kissing variants from results-protocol (fw-*) and results/results.csv (real noise); "
         "HDC, REGAL, IsoRank from results/scalable_hdc.csv. FUGAL ran on CPU, kissing variants on GPU, "
         "HDC on a laptop CPU, so times are indicative only.", ""]
    summary = defaultdict(lambda: defaultdict(list))   # group -> algo -> [(acc, best?, rel to fugal)]
    for g in ["small (n < 10k)", "medium (20k-30k)", "large (> 50k)", "real noise"]:
        if g not in groups:
            continue
        rows = sorted(groups[g], key=lambda x: (x[2], x[0], tkey(x[1])))
        algos = [a for a in ORDER if any(a in r[3] for r in rows)] + \
                sorted({a for r in rows for a in r[3]} - set(ORDER))
        L += [f"## {g}", "", "| dataset | n | noise | " + " | ".join(SHORT.get(a, a) for a in algos) + " | HDC time (simple / scalable) |",
              "|---|---:|---:|" + "---:|" * len(algos) + "---|"]
        for d, t, n, algs in rows:
            best = max(r["acc"] for r in algs.values())
            cells = []
            for a in algos:
                if a not in algs:
                    cells.append("")
                    continue
                v = f"{algs[a]['acc']:.3f}"
                cells.append(f"**{v}**" if algs[a]["acc"] == best else v)
                summary[g][a].append((algs[a]["acc"], algs[a]["acc"] == best, algs[a]["time"],
                                      algs[a]["acc"] - algs["fugal"]["acc"] if "fugal" in algs else None))
            ht = " / ".join(fmt_t(algs[a]["time"]) if a in algs else "-" for a in ("simple-HDC", "scalable-HDC"))
            L.append(f"| {d.removeprefix('fw-')} | {n} | {t} | " + " | ".join(cells) + f" | {ht} |")
        L += ["", f"**Summary, {g}**", "", "| algorithm | cases | mean acc | best in | mean diff vs FUGAL (same cases) | median time |",
              "|---|---:|---:|---:|---:|---:|"]
        for a in algos:
            s = summary[g][a]
            if not s:
                continue
            diffs = [x[3] for x in s if x[3] is not None]
            times = sorted(x[2] for x in s if not math.isnan(x[2]))
            med = times[len(times) // 2] if times else math.nan
            L.append(f"| {a} | {len(s)} | {sum(x[0] for x in s) / len(s):.3f} | {sum(x[1] for x in s)}/{len(s)} | "
                     + (f"{sum(diffs) / len(diffs):+.3f} ({len(diffs)})" if diffs and a != "fugal" else "") + f" | {fmt_t(med)} |")
        L.append("")
    OUT_MD.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
