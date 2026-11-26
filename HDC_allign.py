"""
Unsupervised graph alignment: hyperdimensional node signatures + percolation matching.

    from hdc_align_best import align_graphs
    mapping, info = align_graphs(G1, G2)      # mapping: {node in G1: node in G2}

Only graph structure is used (no seeds, labels or attributes). Pipeline, best config:

 1. Stage-1 signature per node (HDC): 16 local features (degree, triangles, k-core,
    clustering, 2/3-hop reach, neighbour-degree sum, closed non-backtracking walks of
    length 4-12 ~ cycle counts), each rank-normalised within its graph, encoded with
    its own level-hypervector basis, bound to a role vector and bundled; then 2 hops
    of neighbour bundling tagged by permutation. Similarity = cosine, plus a spectral
    (GRAMPA) similarity mixed in.
 2. Anchor refinement: 12 rounds; confident pairs become shared anchors, each node
    bundles anchors within 1-2 hops (computed exactly = the D->infinity limit).
 3. Percolation graph matching with ExpandWhenStuck from the most confident pairs,
    repeated passes seeded by the largest rigid patch of preserved edges.
 4. Vote-based re-matching ("polish") and pairwise-swap local search on preserved edges.
 5. Portfolio of 8 diverse runs (preset="best"; preset="fast" uses 4); the result
    preserving the most edges ("edge correctness", needs no ground truth) is returned.

Requirements: numpy, scipy, networkx. Memory/time are O(n^2) (dense n1 x n2 similarity
and n x n cycle counts): fine up to a few thousand nodes.
"""
import numpy as np
import networkx as nx
import scipy.sparse as sp
import scipy.sparse.csgraph
from scipy.optimize import linear_sum_assignment


# ---------------- HDC primitives ----------------
def rand_hv(rng, n, D):
    return rng.choice([-1.0, 1.0], size=(n, D))

def level_basis(rng, L, D):
    base, flips = rng.choice([-1.0, 1.0], D), rng.permutation(D)
    out, cur, step = [], base.copy(), D // (2 * (L - 1))
    for i in range(L):
        out.append(cur.copy())
        cur[flips[i * step:(i + 1) * step]] *= -1
    return np.array(out)

def rho(X, k=1):
    return np.roll(X, k, axis=1)

def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def adj(G):
    return nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()),
                                    format="csr", dtype=float)

def match(S):
    r, c = linear_sum_assignment(-S)
    return c[np.argsort(r)]

def edge_correctness(E1, A2, m):
    return float(np.mean(np.asarray(A2[m[E1[:, 0]], m[E1[:, 1]]]).ravel() > 0))


# ---------------- stage 1: structural signatures ----------------
def rank_levels(values, L):
    r = np.argsort(np.argsort(values, kind="stable"), kind="stable").astype(float)
    _, inv = np.unique(values, return_inverse=True)
    r = np.bincount(inv, r)[inv] / np.bincount(inv)[inv]
    return np.minimum((r / max(len(values) - 1, 1) * L).astype(int), L - 1)

def node_features(G, A, names):
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    out = {}
    if "degree" in names: out["degree"] = deg
    if "triangles" in names:
        t = nx.triangles(G); out["triangles"] = np.array([t[i] for i in range(n)], float)
    if "core" in names:
        c = nx.core_number(G); out["core"] = np.array([c[i] for i in range(n)], float)
    if "reach2" in names:
        out["reach2"] = np.asarray(((A @ A + A) > 0).sum(1)).ravel() - 1.0
    if "reach3" in names:
        A2 = ((A @ A + A) > 0).astype(float)
        out["reach3"] = np.asarray(((A2 @ A + A2) > 0).sum(1)).ravel() - 1.0
    nb = [f for f in names if f.startswith("nb")and f[2:].isdigit()]
    if nb:
        # closed non-backtracking walks of length k (Ihara recursion) ~ cycles through v
        Ad = A.toarray(); Dm = np.diag(deg)
        Ak_2, Ak_1 = np.eye(n), Ad
        Ak = Ad @ Ad - Dm
        walks = {1: Ad, 2: Ak}
        Ak_2, Ak_1 = Ak_1, Ak
        for k in range(3, max(int(f[2:]) for f in nb) + 1):
            Ak = Ak_1 @ Ad - Ak_2 @ (Dm - np.eye(n))
            walks[k] = Ak
            Ak_2, Ak_1 = Ak_1, Ak
        for f in nb:
            out[f] = np.diag(walks[int(f[2:])]).copy()
    if "clust" in names:
        cl = nx.clustering(G); out["clust"] = np.array([cl[i] for i in range(n)], float)
    if "nbrdeg" in names:
        out["nbrdeg"] = np.asarray(A @ deg).ravel()
    return out

def signature(G, A, basis, feats, L):
    X = 0
    for f, vals in node_features(G, A, feats).items():
        X = X + basis["roles"][f] * basis["levels"][f][rank_levels(vals, L)]
    return X

def structural(A, X, K):
    Z, P = unit(X), X
    for k in range(1, K + 1):
        P = A @ P
        P = P / (np.abs(P).max() + 1e-9)
        Z = Z + rho(unit(P), k)
    return unit(Z)


# ---------------- stage 2: anchor refinement ----------------
def anchor_mem(A, X, hops, w2):
    F, P = 2 * X, X
    P = A @ P; F = F + rho(P, 1)
    if hops >= 2:
        P = A @ P; F = F + w2 * rho(P, 2)
    return unit(F)

def mutual_confident(S, frac):
    b12, b21 = S.argmax(1), S.argmax(0)
    mutual = np.where(b21[b12] == np.arange(len(b12)))[0]
    top2 = np.sort(S, axis=1)[:, -2:]
    margin = (top2[:, 1] - top2[:, 0])[mutual]
    keep = mutual[np.argsort(-margin)[: int(frac * S.shape[0])]]
    return keep, b12[keep]

def hungarian_confident(S, frac):
    m = match(S)
    s = S[np.arange(len(m)), m]
    top2 = np.sort(S, axis=1)[:, -2:]
    conf = s - np.where(np.isclose(top2[:, 1], s), top2[:, 0], top2[:, 1])
    keep = np.argsort(-conf)[: int(frac * S.shape[0])]
    return keep, m[keep]


def align_once(G1, G2, A1, A2, rng, c):
    D, n1, n2 = c["D"], A1.shape[0], A2.shape[0]
    feats = c["feats"]
    basis = {"levels": {f: level_basis(rng, c["L"], D) for f in feats},
             "roles": {f: rand_hv(rng, 1, D)[0] for f in feats}}
    Z1 = structural(A1, signature(G1, A1, basis, feats, c["L"]), c["K"])
    Z2 = structural(A2, signature(G2, A2, basis, feats, c["L"]), c["K"])
    S0 = Z1 @ Z2.T
    if c["gw"]:
        G = grampa(A1, A2, c["geta"])
        S0 = S0 + c["gw"] * (G - G.mean()) / (G.std() + 1e-12) * S0.std()
    S = S0
    select = mutual_confident if c["select"] == "mutual" else hungarian_confident
    for r in range(c["rounds"]):
        frac = min(c["f0"] + c["fstep"] * r, c["fmax"])
        a1, a2 = select(S, frac)
        if c["exact"]:
            # D -> infinity limit of the HD anchor memory: anchor vectors become
            # one-hot, rho^k becomes a separate block per hop, cosine as before.
            na = len(a1)
            X1 = sp.csr_matrix((np.ones(na), (a1, np.arange(na))), shape=(n1, na))
            X2 = sp.csr_matrix((np.ones(na), (a2, np.arange(na))), shape=(n2, na))
            F1 = [2 * X1, A1 @ X1]; F2 = [2 * X2, A2 @ X2]
            if c["hops"] >= 2:
                F1.append(c["w2"] * (A1 @ F1[1])); F2.append(c["w2"] * (A2 @ F2[1]))
            F1, F2 = sp.hstack(F1).tocsr(), sp.hstack(F2).tocsr()
            n_1 = np.sqrt(np.asarray(F1.multiply(F1).sum(1)).ravel()) + 1e-9
            n_2 = np.sqrt(np.asarray(F2.multiply(F2).sum(1)).ravel()) + 1e-9
            S = c["w0"] * S0 + (F1 @ F2.T).toarray() / n_1[:, None] / n_2[None, :]
        else:
            R = rand_hv(rng, len(a1), D)
            X1 = np.zeros((n1, D)); X1[a1] = R
            X2 = np.zeros((n2, D)); X2[a2] = R
            S = c["w0"] * S0 + anchor_mem(A1, X1, c["hops"], c["w2"]) @ anchor_mem(A2, X2, c["hops"], c["w2"]).T
    return S0, S


DEFAULTS = dict(D=4096, L=40, K=3, feats=("degree", "triangles", "core", "reach2"),
                rounds=6, f0=0.1, fstep=0.1, fmax=0.6, select="mutual",
                hops=2, w2=0.5, w0=0.2, exact=False, restarts=1, gw=0.0, geta=0.5, polish=0, peps=0.1,
                perc=False, perc_seeds=0.1, perc_r=2, perc_from="S0", perc_passes=1, ews="mutual", ls=0, pass_seeds="all")

def percolate(A1, A2, s1, s2, S0, r=2, max_expand=20, ews="mutual"):
    """Percolation graph matching with ExpandWhenStuck (Kazemi, Hassani, Grossglauser 2015).

    Seeds only spread marks (they are not trusted as matches). A pair (i, j) gets one
    mark from every spreading pair (a, b) with a~i and b~j. Repeatedly match the
    unmatched pair with most marks (>= r), tie-broken by stage-1 similarity, and let
    it spread. When stuck, unmatched pairs with >=1 mark that are mutual best
    candidates spread marks as provisional seeds. Returns m (-1 = unmatched)."""
    n1, n2 = A1.shape[0], A2.shape[0]
    nb1 = np.split(A1.indices, A1.indptr[1:-1]); nb2 = np.split(A2.indices, A2.indptr[1:-1])
    Mk = np.zeros((n1, n2))
    lo, hi = S0.min(), S0.max()
    tie = 0.9 * (S0 - lo) / (hi - lo + 1e-12)
    used = set()
    def spread(a, b):
        if (a, b) in used: return
        used.add((a, b))
        Mk[np.ix_(nb1[a], nb2[b])] += 1
    for a, b in zip(s1, s2): spread(int(a), int(b))
    m = -np.ones(n1, int); free1 = np.ones(n1, bool); free2 = np.ones(n2, bool)
    expand = 0
    while True:
        score = np.where(free1[:, None] & free2[None, :], Mk + tie, -1.0)
        while True:
            k = int(score.argmax()); i, j = divmod(k, n2)
            if score[i, j] < 0 or Mk[i, j] < r: break   # no free pair left / too few marks
            m[i] = j; free1[i] = False; free2[j] = False
            score[i, :] = -1; score[:, j] = -1
            spread(i, j)
            sub = Mk[np.ix_(nb1[i], nb2[j])] + tie[np.ix_(nb1[i], nb2[j])]
            ok = free1[nb1[i]][:, None] & free2[nb2[j]][None, :]
            score[np.ix_(nb1[i], nb2[j])] = np.where(ok, sub, -1.0)
        if expand >= max_expand or not free1.any():
            break
        expand += 1
        if ews == "full":
            # Kazemi et al.: every unused neighbouring pair of a matched pair spreads
            mi = np.where(m >= 0)[0]
            new = set()
            for i in mi:
                for a in nb1[i][free1[nb1[i]]]:
                    for b in nb2[m[i]][free2[nb2[m[i]]]]:
                        if (int(a), int(b)) not in used: new.add((int(a), int(b)))
        else:
            cand = np.where((Mk >= 1) & free1[:, None] & free2[None, :], Mk + tie, -1.0)
            b12, b21 = cand.argmax(1), cand.argmax(0)
            new = [(i, int(b12[i])) for i in np.where(free1)[0]
                   if cand[i, b12[i]] >= 1 and b21[b12[i]] == i and (i, int(b12[i])) not in used]
        if not new:
            break
        for a, b in new: spread(a, b)
    return m

def polish(A1, A2, E1, m, ec, S, iters, eps):
    """Re-match on exact neighbour votes (how many of i's neighbours are matched to
    j's neighbours), tie-broken by the previous similarity; stop when edge
    correctness no longer improves. Unsupervised."""
    n1, n2 = A1.shape[0], A2.shape[0]
    Sn = S / (np.abs(S).max() + 1e-12)
    for _ in range(iters):
        P = sp.csr_matrix((np.ones(n1), (np.arange(n1), m)), shape=(n1, n2))
        V = (A1 @ P @ A2.T).toarray()
        m2 = match(V + eps * Sn)
        ec2 = edge_correctness(E1, A2, m2)
        if ec2 <= ec:
            break
        m, ec = m2, ec2
    return m, ec

def local_search(A1, A2, E1, m, sweeps=30, cands=3):
    """Swap the images of two nodes whenever that preserves more edges.
    Candidates for node i: the G2 nodes with most votes (matched neighbours)."""
    n1, n2 = A1.shape[0], A2.shape[0]
    nb1 = np.split(A1.indices, A1.indptr[1:-1])
    A2b = A2.astype(bool).tocsr()
    A2d = A2b.toarray()
    inv = -np.ones(n2, int); inv[m] = np.arange(n1)
    def c(i, j, excl):
        nb = nb1[i]; nb = nb[nb != excl]
        return int(A2d[j, m[nb]].sum())
    for _ in range(sweeps):
        P = sp.csr_matrix((np.ones(n1), (np.arange(n1), m)), shape=(n1, n2))
        V = (A1 @ P @ A2.T).toarray()
        cur = V[np.arange(n1), m]
        order = np.argsort(cur - V.max(1))          # most "unhappy" nodes first
        touched = np.zeros(n1, bool); gained = 0
        for i in order:
            if touched[i] or V[i].max() <= cur[i]: continue
            for jp in np.argsort(-V[i])[:cands]:
                if jp == m[i]: continue
                k = inv[jp]; j = m[i]
                if k < 0:                            # jp unused (unequal sizes)
                    d = c(i, jp, -1) - c(i, j, -1)
                else:
                    if touched[k]: continue
                    d = (c(i, jp, k) + c(k, j, i)) - (c(i, j, k) + c(k, jp, i))
                if d > 0:
                    if k >= 0: m[k] = j; inv[j] = k; touched[k] = True
                    else: inv[j] = -1
                    m[i] = jp; inv[jp] = i; touched[i] = True; gained += d
                    break
        if gained == 0: break
    return m, edge_correctness(E1, A2, m)

def align(G1, G2, seed=0, portfolio=None, **cfg):
    """portfolio: list of config overrides; every member x restarts is run and the
    result with the highest edge correctness (no ground truth needed) is kept."""
    base = {**DEFAULTS, **cfg}
    A1, A2 = adj(G1), adj(G2)
    E1 = np.array(G1.edges())
    best = None
    for pi, over in enumerate(portfolio or [{}]):
        c = {**base, **over}
        for k in range(c["restarts"]):
            rng = np.random.default_rng(seed * 1000 + 100 * pi + k)
            S0, S = align_once(G1, G2, A1, A2, rng, c)
            if c["perc"]:
                a1, a2 = hungarian_confident(S0 if c["perc_from"] == "S0" else S, c["perc_seeds"])
                m, ec = None, -1
                for _ in range(c["perc_passes"]):
                    mp = percolate(A1, A2, a1, a2, S0, c["perc_r"], ews=c["ews"])
                    Sp = S / (np.abs(S).max() + 1e-12)
                    ok = mp >= 0
                    Sp[np.where(ok)[0], mp[ok]] += 10.0        # keep percolated matches
                    mm = match(Sp); e = edge_correctness(E1, A2, mm)
                    if c["polish"]:
                        mm, e = polish(A1, A2, E1, mm, e, Sp, c["polish"], c["peps"])
                    if c["ls"]:
                        mm, e = local_search(A1, A2, E1, mm.copy(), c["ls"])
                    if e <= ec: break
                    m, ec = mm, e
                    if c["pass_seeds"] == "giant":            # next pass: largest rigid patch only
                        keep = np.asarray(A2[m[E1[:, 0]], m[E1[:, 1]]]).ravel() > 0
                        Ek = E1[keep]
                        C = sp.csr_matrix((np.ones(len(Ek)), (Ek[:, 0], Ek[:, 1])), shape=(len(m), len(m)))
                        ncomp, lab = sp.csgraph.connected_components(C, directed=False)
                        big = np.bincount(lab).argmax()
                        okc = lab == big
                        a1, a2 = np.where(okc)[0], m[okc]
                    elif c["pass_seeds"] == "consistent":       # next pass: only vote-confirmed pairs
                        P = sp.csr_matrix((np.ones(len(m)), (np.arange(len(m)), m)), shape=(A1.shape[0], A2.shape[0]))
                        V = (A1 @ P @ A2.T).toarray()
                        v = V[np.arange(len(m)), m]
                        okc = (v >= 2) & (v >= V.max(1))
                        a1, a2 = np.where(okc)[0], m[okc]
                    else:
                        a1, a2 = np.arange(len(m)), m          # next pass: all pairs as seeds
            else:
                m = match(S)
                ec = edge_correctness(E1, A2, m)
                if c["polish"]:
                    m, ec = polish(A1, A2, E1, m, ec, S, c["polish"], c["peps"])
            if c["ls"]:
                m, ec = local_search(A1, A2, E1, m.copy(), c["ls"])
            if best is None or ec > best["ec"]:
                best = dict(S0=S0, S=S, m=m, ec=ec, member=pi, restart=k)
    return best


# ---------------- spectral stage-1 similarity (GRAMPA, Fan-Mao-Wu-Xu 2019) ----------------
def grampa(A1, A2, eta=0.2):
    d = max(A1.sum() / A1.shape[0], 1.0)
    l1, U = np.linalg.eigh(A1.toarray() / np.sqrt(d))
    l2, V = np.linalg.eigh(A2.toarray() / np.sqrt(d))
    a, b = U.T @ np.ones(A1.shape[0]), V.T @ np.ones(A2.shape[0])
    W = (a[:, None] * b[None, :]) / ((l1[:, None] - l2[None, :]) ** 2 + eta ** 2)
    X = U @ W @ V.T
    return X / (np.abs(X).max() + 1e-12)


# ---------------- best configuration and convenience API ----------------
FEATS = ["degree", "triangles", "core", "reach2", "clust", "nbrdeg", "reach3",
         "nb4", "nb5", "nb6", "nb7", "nb8", "nb9", "nb10", "nb11", "nb12"]
_CORE = dict(feats=FEATS, K=2, rounds=12, fmax=1.0, select="hungarian", exact=True,
             gw=0.5, polish=20, perc_seeds=0.1, perc_passes=6, ews="full", ls=30,
             pass_seeds="giant")
# Default: 8 diverse runs (different spectral weight, seed count, hops); the result
# preserving the most edges wins. ~60 s for a 1000-node pair.
BEST = dict(_CORE, portfolio=[{"perc": True, "restarts": 2}, {"perc": True, "gw": 1.0},
                              {"perc": True, "gw": 2.0}, {"perc": True, "perc_seeds": 0.2},
                              {"perc": True, "gw": 0.0}, {"perc": True, "K": 1},
                              {"perc": False}])
# Faster: 4 runs, ~25 s for a 1000-node pair; slightly less robust on hard graphs.
FAST = dict(_CORE, portfolio=[{"perc": True, "restarts": 3}, {"perc": False, "restarts": 1}])


def align_graphs(G1, G2, seed=0, preset="best", **overrides):
    """Align two undirected networkx graphs with arbitrary node labels.

    preset: "best" (8 diverse runs, default) or "fast" (4 runs).
    Returns (mapping, info): mapping is {G1 node: G2 node}; info holds
    'edge_correctness' (share of G1 edges mapped onto G2 edges) and which portfolio
    member won. If G1 has more nodes than G2, the alignment is computed the other way
    round and inverted, so the extra G1 nodes are left unmapped."""
    if G1.number_of_nodes() > G2.number_of_nodes():
        inv, info = align_graphs(G2, G1, seed, preset, **overrides)
        mapping = {v: u for u, v in inv.items()}
        E = [(mapping[a], mapping[b]) for a, b in G1.edges() if a in mapping and b in mapping]
        info["edge_correctness"] = sum(G2.has_edge(a, b) for a, b in E) / max(G1.number_of_edges(), 1)
        return mapping, info
    n1, n2 = list(G1.nodes()), list(G2.nodes())
    H1 = nx.relabel_nodes(nx.Graph(G1), {u: i for i, u in enumerate(n1)})
    H2 = nx.relabel_nodes(nx.Graph(G2), {u: i for i, u in enumerate(n2)})
    H1.remove_edges_from(nx.selfloop_edges(H1)); H2.remove_edges_from(nx.selfloop_edges(H2))
    res = align(H1, H2, seed=seed, **{**(FAST if preset == "fast" else BEST), **overrides})
    mapping = {n1[i]: n2[int(j)] for i, j in enumerate(res["m"])}
    return mapping, dict(edge_correctness=res["ec"], member=res["member"], restart=res["restart"])


def _demo():
    import time
    for name, G, p in [("Barabasi-Albert n=1000, 25% edges removed", nx.barabasi_albert_graph(1000, 4, seed=3), 0.25),
                       ("random 6-regular n=1000, 10% edges removed", nx.random_regular_graph(6, 1000, seed=3), 0.10)]:
        rng = np.random.default_rng(3)
        perm = rng.permutation(1000)
        G2 = nx.relabel_nodes(G, {i: f"v{perm[i]}" for i in range(1000)})   # string labels on purpose
        deg = dict(G2.degree())
        for u, v in [list(G2.edges())[i] for i in rng.permutation(G2.number_of_edges())]:
            if rng.random() < p and deg[u] > 1 and deg[v] > 1:
                G2.remove_edge(u, v); deg[u] -= 1; deg[v] -= 1
        t = time.time()
        mapping, info = align_graphs(G, G2)
        acc = np.mean([mapping[i] == f"v{perm[i]}" for i in range(1000)])
        print(f"{name}: accuracy {acc:.1%}, edge correctness {info['edge_correctness']:.3f}, {time.time()-t:.0f}s")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1 or sys.argv[1] == "--demo":
        _demo()
    elif len([a for a in sys.argv[1:] if not a.startswith('--')]) >= 2:
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if not a.startswith('--')] + [a for a in sys.argv[1:] if a.startswith('--')]
        # python hdc_align_best.py g1.edgelist g2.edgelist [out.tsv] [--fast]
        G1 = nx.read_edgelist(sys.argv[1]); G2 = nx.read_edgelist(sys.argv[2])
        mapping, info = align_graphs(G1, G2, preset="fast" if "--fast" in sys.argv else "best")
        out = open(sys.argv[3], "w") if len(sys.argv) > 3 else sys.stdout
        for u, v in mapping.items(): print(f"{u}\t{v}", file=out)
        print(f"edge correctness: {info['edge_correctness']:.4f}", file=sys.stderr)