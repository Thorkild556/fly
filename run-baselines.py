"""run-baselines.py

REGAL and IsoRank on framework_noise datasets, scored exactly like run-scalable-hdc.py
(target labels randomly permuted with seed 0, accuracy = fraction of all n nodes correct).
Rows are appended to results/scalable_hdc.csv.

The algorithms follow Framework_GraphAlignment/algorithms (REGAL/xnetmf.py, isorank/isorank2.py)
with the framework's default arguments (_REGAL_args, _ISO_args in experiment/__init__.py), but
vectorised / sparse so they fit n ~ 28k in memory; the maths is the same.

  REGAL   xNetMF: log2-bucketed degree counts of k-hop neighbours (k = 0..untillayer=2,
          weight alpha^k, alpha = 0.01), p = k*log2(N) random landmarks (k = 10), Nystrom
          embedding, row-normalised.  Then
            REGAL-top1       nearest G2 embedding per G1 node (original REGAL, KD-tree; not 1-to-1)
            REGAL-hungarian  Hungarian on the full Euclidean cost matrix (framework, mt = -3)
  IsoRank S <- alpha W1^T S W2 + (1 - alpha) L, W = D^-1 A, alpha = 0.9, 100 iterations
          (tol 1e-12), L_ij = min(d_i, d_j) / max(d_i, d_j) for all pairs (lalpha = 10000).
            IsoRank-hungarian  Hungarian on S (framework, mt = 3)
            IsoRank-top1       row argmax of S

    .venv/bin/python run-baselines.py --algo regal --datasets condmat --targets 15
"""
import argparse, csv, json, math, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FW = ROOT / "data" / "framework_noise"
OUT = ROOT / "results" / "scalable_hdc.csv"
TAG = "@@RESULT@@ "
COLS = ("algorithm", "dataset", "target", "n", "device", "time_s", "peak_rss_mb", "accuracy")


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 ** 2 if sys.platform == "darwin" else r / 1024


def load(name, target):
    import numpy as np, networkx as nx
    sys.path.insert(0, str(ROOT))
    from helpers.graph_io import read_graph_pair
    info = json.loads((FW / "datasets.json").read_text())[name]
    d = FW / info["dir"]
    Gq, Gt, n, _ = read_graph_pair(d / f"{name}-0.txt", d / f"{name}-{target}.txt")
    perm = np.random.default_rng(0).permutation(n)          # query i  <->  target perm[i]
    Gt = nx.relabel_nodes(Gt, {i: int(perm[i]) for i in range(n)})

    def csr(G):
        A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float64)
        A.setdiag(0); A.eliminate_zeros()
        return ((A + A.T) > 0).astype(np.float64).tocsr()
    return csr(Gq), csr(Gt), n, perm


# ------------------------------------------------------------------ REGAL (xNetMF)
def xnetmf(A, untillayer=2, alpha=0.01, k=10, buckets=2, seed=0):
    import numpy as np, scipy.sparse as sp
    N = A.shape[0]
    deg = np.asarray(A.sum(0)).ravel().astype(int)
    nf = int(math.log(deg.max(), buckets)) + 1
    onehot = np.zeros((N, nf))
    ok = deg > 0                                          # degree-0 nodes do not contribute
    onehot[np.where(ok)[0], [int(math.log(d, buckets)) for d in deg[ok]]] = 1
    I = sp.identity(N, format="csr")
    seen = I.copy(); frontier = I.copy()
    F = onehot.copy()                                     # layer 0: the node itself
    for layer in range(1, untillayer + 1):
        reach = ((frontier @ A) > 0).astype(np.float64)
        new = (reach - reach.multiply(seen)).tocsr(); new.eliminate_zeros()   # exactly `layer` hops
        if new.nnz == 0:
            break
        F += alpha ** layer * (new @ onehot)
        seen = ((seen + new) > 0).astype(np.float64).tocsr(); frontier = new
    p = min(int(k * math.log(N, 2)), N)
    np.random.seed(seed)
    land = np.random.permutation(np.arange(N))[:p]
    D2 = (F ** 2).sum(1)[:, None] + (F[land] ** 2).sum(1)[None] - 2 * F @ F[land].T
    C = np.exp(-np.sqrt(np.maximum(D2, 0)))
    U, X, _ = np.linalg.svd(np.linalg.pinv(C[land]))
    R = C @ (U @ np.diag(np.sqrt(X)))
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def run_regal(A1, A2, n, perm):
    import numpy as np, scipy.sparse as sp
    from sklearn.neighbors import KDTree
    from scipy.optimize import linear_sum_assignment
    rows = []
    t0 = time.perf_counter()
    E = xnetmf(sp.block_diag([A1, A2], format="csr"))
    E1, E2 = E[:n], E[n:]
    t_emb = time.perf_counter() - t0
    t = time.perf_counter()
    _, ind = KDTree(E2).query(E1, k=1)
    rows.append(("REGAL-top1", t_emb + time.perf_counter() - t, peak_rss_mb(),
                 float(np.mean(ind[:, 0] == perm))))
    t = time.perf_counter()
    cost = np.sqrt(np.maximum((E1 ** 2).sum(1)[:, None] + (E2 ** 2).sum(1)[None] - 2 * E1 @ E2.T, 0))
    r, c = linear_sum_assignment(cost)
    rows.append(("REGAL-hungarian", t_emb + time.perf_counter() - t, peak_rss_mb(),
                 float(np.mean(c[np.argsort(r)] == perm))))
    return rows


# ------------------------------------------------------------------ IsoRank
def isorank_S(A1, A2, n, alpha=0.9, maxiter=100, tol=1e-12, block=2048):
    import numpy as np, torch

    def tsp(M):
        M = M.tocsr().astype(np.float32)
        return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                       torch.from_numpy(M.data), size=M.shape)
    d1 = np.asarray(A1.sum(1)).ravel(); d2 = np.asarray(A2.sum(1)).ravel()
    inv1 = np.where(d1 > 0, 1 / np.maximum(d1, 1), 0); inv2 = np.where(d2 > 0, 1 / np.maximum(d2, 1), 0)
    # S_new = alpha * W1^T S W2 + K,  W = D^-1 A  ->  W1^T S W2 = A1 (D1^-1 S D2^-1) A2
    A1t, A2t = tsp(A1), tsp(A2)
    i1 = torch.from_numpy(inv1.astype(np.float32))[:, None]; i2 = torch.from_numpy(inv2.astype(np.float32))[None]
    a = torch.from_numpy(d1.astype(np.float32))[:, None]; b = torch.from_numpy(d2.astype(np.float32))[None]
    K = torch.empty(n, n)
    for s in range(0, n, block):                         # L_ij = min/max degree ratio, 0 if a degree is 0
        aa = a[s:s + block]
        K[s:s + block] = torch.where(torch.maximum(aa, b) > 0, torch.minimum(aa, b) / torch.maximum(aa, b).clamp_min(1), 0)
    K *= (1 - alpha)
    S = torch.full((n, n), 1.0 / (n * n))
    for it in range(maxiter):
        X = torch.sparse.mm(A1t, S * i1 * i2)            # A1 (D1^-1 S D2^-1)
        for s in range(0, n, block):                     # right multiply by symmetric A2, in row blocks
            X[s:s + block] = torch.sparse.mm(A2t, X[s:s + block].T.contiguous()).T
        X.mul_(alpha).add_(K)
        delta = torch.linalg.vector_norm(X - S).item()
        S = X; del X
        if delta < tol:
            break
    print(f"isorank: {it + 1} iterations, last delta {delta:.3g}", flush=True)
    return S


def run_isorank(A1, A2, n, perm):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    t0 = time.perf_counter()
    S = isorank_S(A1, A2, n)
    t_iter = time.perf_counter() - t0
    rows = []
    t = time.perf_counter()
    top = S.argmax(1).numpy()
    rows.append(("IsoRank-top1", t_iter + time.perf_counter() - t, peak_rss_mb(), float(np.mean(top == perm))))
    t = time.perf_counter()
    Sn = S.numpy(); del S
    r, c = linear_sum_assignment(Sn, maximize=True)
    rows.append(("IsoRank-hungarian", t_iter + time.perf_counter() - t, peak_rss_mb(),
                 float(np.mean(c[np.argsort(r)] == perm))))
    return rows


def worker(algo, name, target):
    A1, A2, n, perm = load(name, target)
    rows = (run_regal if algo == "regal" else run_isorank)(A1, A2, n, perm)
    for alg, dt, rss, acc in rows:
        print(TAG + json.dumps(dict(algorithm=alg, dataset=f"fw-{name}", target=target, n=n, device="cpu",
                                    time_s=round(dt, 2), peak_rss_mb=round(rss, 1), accuracy=round(acc, 4))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["regal", "isorank"], required=True)
    ap.add_argument("--datasets", nargs="+", default=["condmat", "deezer"])
    ap.add_argument("--targets", nargs="+", default=["5", "10", "15", "20", "25"])
    ap.add_argument("--worker", nargs=3)
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    with OUT.open("a", newline="") as f:
        w = csv.writer(f)
        for ds in a.datasets:
            for t in a.targets:
                p = subprocess.run([sys.executable, __file__, "--algo", a.algo, "--worker", a.algo, ds, t],
                                   capture_output=True, text=True)
                rows = [json.loads(l[len(TAG):]) for l in p.stdout.splitlines() if l.startswith(TAG)]
                if not rows:
                    print(f"FAILED {ds}/{t}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}", flush=True)
                for r in rows:
                    w.writerow([r[k] for k in COLS]); f.flush()
                    print(r, flush=True)


if __name__ == "__main__":
    main()
