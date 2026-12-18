"""run-scalable-hdc.py

Runs scalable_HDC.align_csr (--algo scalable-HDC) or HDC_allign_simple.align_csr
(--algo simple-HDC) on the datasets of run-tests.py, scored like run-tests.py
(accuracy = fraction of all n nodes mapped to their true partner).  Datasets, files and
ground truth come from run-tests.py's DATASETS table, so the numbers are directly
comparable with results-protocol/results.csv.  The target graph's node labels are randomly
permuted first (seed 0), so node order cannot leak the identity ground truth.  Each run is
its own subprocess (clean peak memory); time_s is the align_csr call only.  Rows are
appended to results/scalable_hdc.csv, and runs that already have a row are skipped.

    .venv/bin/python run-scalable-hdc.py --algo simple-HDC --datasets fw-small fw-medium
    .venv/bin/python run-scalable-hdc.py --datasets fw-condmat --targets 15
    .venv/bin/python run-scalable-hdc.py --datasets voles highschool MultiMagna   # real noise
"""
import argparse, csv, importlib.util, json, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "scalable_hdc.csv"
TAG = "@@RESULT@@ "
COLS = ("algorithm", "dataset", "target", "n", "device", "time_s", "peak_rss_mb", "accuracy")
ALGOS = {"scalable-HDC": "scalable_HDC", "simple-HDC": "HDC_allign_simple"}


def run_tests():
    spec = importlib.util.spec_from_file_location("run_tests", ROOT / "run-tests.py")
    rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
    return rt


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 ** 2 if sys.platform == "darwin" else r / 1024


def worker(algo, dataset, target):
    import numpy as np, networkx as nx
    sys.path.insert(0, str(ROOT))
    import importlib
    rt = run_tests()
    align_csr = importlib.import_module(ALGOS[algo]).align_csr
    Gq, Gt, n, ids = rt.load_graphs(dataset, target)
    perm = np.random.default_rng(0).permutation(n)          # target node v is renamed perm[v]
    Gt = nx.relabel_nodes(Gt, {i: int(perm[i]) for i in range(n)})

    def csr(G):
        A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float32)
        A.setdiag(0); A.eliminate_zeros()
        return ((A + A.T) > 0).astype(np.float32).tocsr()

    A1, A2 = csr(Gq), csr(Gt)
    t0 = time.perf_counter()
    m, _ = align_csr(A1, A2, seed=0)
    dt = time.perf_counter() - t0
    inv = np.argsort(perm)                                    # undo the renaming
    m = np.asarray(m)
    col = np.where(m >= 0, inv[np.maximum(m, 0)], -1)
    acc = rt.accuracy(np.arange(n), col, dataset, target, n, ids)
    print(TAG + json.dumps(dict(algorithm=algo, dataset=dataset, target=target, n=n, device="cpu",
                                time_s=round(dt, 2), peak_rss_mb=round(peak_rss_mb(), 1),
                                accuracy=round(float(acc), 4))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["fw-medium"])
    ap.add_argument("--targets", nargs="+", default=None, help="default: all targets of each dataset")
    ap.add_argument("--algo", default="scalable-HDC", choices=list(ALGOS))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--timeout", type=float, default=3 * 3600)
    ap.add_argument("--worker", nargs=3)
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    rt = run_tests()
    names = []
    for d in a.datasets:
        names += rt.DATASET_GROUPS.get(d, [d])
    done = set()
    if OUT.exists():
        done = {(r["algorithm"], r["dataset"], r["target"]) for r in csv.DictReader(OUT.open())}
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        for ds in names:
            for t in (a.targets or list(rt.DATASETS[ds]["targets"])):
                if t not in rt.DATASETS[ds]["targets"]:
                    continue
                if (a.algo, ds, t) in done and not a.rerun:
                    print(f"skip {a.algo} {ds}/{t} (done)", flush=True)
                    continue
                try:
                    p = subprocess.run([sys.executable, __file__, "--worker", a.algo, ds, t],
                                       capture_output=True, text=True, timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    print(f"TIMEOUT {a.algo} {ds}/{t} after {a.timeout:.0f}s", flush=True)
                    continue
                rows = [json.loads(l[len(TAG):]) for l in p.stdout.splitlines() if l.startswith(TAG)]
                if not rows:
                    print(f"FAILED {a.algo} {ds}/{t}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}", flush=True)
                    continue
                r = rows[0]
                w.writerow([r[k] for k in COLS]); f.flush()
                print(r, flush=True)


if __name__ == "__main__":
    main()
