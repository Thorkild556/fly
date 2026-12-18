"""
hdc_align_simple - unsupervised graph alignment with hyperdimensional codes + vote propagation.

    from hdc_align_simple import align_graphs, align_csr
    mapping, info = align_graphs(G1, G2)     # networkx graphs -> {G1 node: G2 node}
    m, info = align_csr(A1, A2)              # scipy CSR adjacency -> m[i] = G2 node of G1 node i

    python hdc_align_simple.py g1.edgelist g2.edgelist out.tsv

Requires numpy, scipy, numba, faiss-cpu (networkx only for align_graphs / CLI).

The algorithm, in six steps
 1. ENCODE. Each node's degree becomes a rank level (40 levels). Level l has a +-1
    hypervector; neighbouring levels share most bits, so similar degrees give similar
    vectors. A node's code adds up the level vectors of itself and of the end points of all
    walks of length k = 1..5 from it (each hop rotated by k positions so hops stay apart)
    and takes the sign: one 1024-bit code per node. Similar neighbourhoods give a small
    Hamming distance, in both graphs, without any shared node ids.
 2. CANDIDATES AND SEEDS. For every G1 node, its 8 nearest G2 codes (FAISS, Hamming).
    A greedy one-to-one matching on code similarity; the 10% of nodes whose match is
    clearly better than their second choice become seeds. Seeds only vote; they are not
    committed, so the many wrong seeds at high noise do little harm.
 3. PROPAGATE (percolation). A matched or seed pair (a, b) votes for every pair (a', b') of
    a neighbour of a and a neighbour of b. In rounds, the strongest 2% of pairs with at
    least min(2, degree) votes are accepted (most votes first, code similarity breaks ties),
    and the votes are counted again.
 4. COMPLETE. Nodes still unmatched take their best candidate by votes + similarity; nodes
    tied on votes (e.g. the leaves of a hub) are placed together by maximum matching.
 5. IMPROVE. Local search moves a node, or swaps two, whenever that preserves more edges.
    Steps 3-5 are repeated with the largest consistent part of the result (the largest
    connected set of nodes whose edges are all preserved) as the new seeds, while edge
    correctness - the share of G1 edges that land on G2 edges, needing no ground truth -
    keeps rising. Graphs up to 5000 nodes do this 3 times with fresh level vectors.
 6. REPAIR. Nodes on G2 edges that no G1 edge explains are re-assigned among their own
    images by exact assignment (Hungarian), kept only if edge correctness rises.
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching, reverse_cuthill_mckee
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from numba import njit
import faiss

DEFAULTS = dict(L=40, K=5, D=1024, knn=8, seed_frac=0.1, passes=6, ls=30, restarts="auto", hub=1000, step=0.02, repair=10,
                min_ec=0.4, max_restarts=6)   # min_ec: edge correctness below this = failed seeding; 0 disables


# ------------------------------------------------------------------ 1. encode
def level_vectors(rng, L, D):
    """L graded +-1 vectors: each step flips a fresh D/(2(L-1)) bits, so cos(l, l') = 1 - |l-l'|/(L-1)."""
    v, flips, step = rng.choice([-1.0, 1.0], D), rng.permutation(D), D // (2 * (L - 1))
    out = []
    for l in range(L):
        out.append(v.copy())
        v[flips[l * step:(l + 1) * step]] *= -1
    return np.array(out, np.float32)


def encode(A, deg, L, K, D, rng_seed):
    """Bit-packed codes sign( sum_k rho^k(H_k B) / ||H_k B|| ), H_k = A^k onehot(level)."""
    n = A.shape[0]
    r = rankdata(deg, method="average") - 1.0
    lev = np.minimum((r / max(n - 1, 1) * L).astype(np.int64), L - 1)
    B = level_vectors(np.random.default_rng(rng_seed), L, D)        # L x D
    H = sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), lev)), shape=(n, L))
    Z = np.zeros((n, D), np.float32)
    for k in range(K + 1):
        if k:
            H = A @ H                                                 # walk counts per level
        H = np.asarray(H.toarray() if sp.issparse(H) else H, np.float32)
        for r in range(0, n, 8192):                                   # row blocks: low memory
            HB = H[r:r + 8192] @ B                                    # bundle of level vectors
            Z[r:r + 8192] += np.roll(HB, k, axis=1) / (np.linalg.norm(HB, axis=1, keepdims=True) + 1e-9)
    return np.packbits(Z > 0, axis=1)


@njit(cache=True)
def _sim(c1, c2, i, j, D):
    """Fraction of differing bits -> similarity in [0, 1)."""
    s = 0
    for w in range(c1.shape[1]):
        x = c1[i, w] ^ c2[j, w]
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        s += (x * np.uint64(0x0101010101010101)) >> np.uint64(56)
    return 0.999 * (1.0 - s / D)


@njit(cache=True)
def _sims(c1, c2, ri, cj, D):
    out = np.empty(ri.shape[0])
    for t in range(ri.shape[0]):
        out[t] = _sim(c1, c2, ri[t], cj[t], D)
    return out


# ------------------------------------------------------------------ graph helpers
@njit(cache=True)
def _has_edge(ip, ix, u, v):
    lo, hi = ip[u], ip[u + 1]
    while lo < hi:
        mid = (lo + hi) >> 1
        if ix[mid] == v:
            return True
        if ix[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return False


@njit(cache=True)
def _edge_corr(ip1, ix1, ip2, ix2, m):
    tot = 0; ok = 0
    for u in range(ip1.shape[0] - 1):
        for p in range(ip1[u], ip1[u + 1]):
            v = ix1[p]
            if v > u:
                tot += 1
                ok += _has_edge(ip2, ix2, m[u], m[v])
    return ok / max(tot, 1)


@njit(cache=True)
def _count(ip1, ix1, ip2, ix2, m, taken, i, hub, cnt, touched):
    """cnt[j] = number of matched neighbours x of i whose image m[x] is adjacent to free j
    (voters of degree > hub are skipped). Returns how many j were touched."""
    nt = 0
    for p in range(ip1[i], ip1[i + 1]):
        x = ix1[p]; y = m[x]
        if y < 0 or ip1[x + 1] - ip1[x] > hub:
            continue
        for q in range(ip2[y], ip2[y + 1]):
            j = ix2[q]
            if not taken[j]:
                if cnt[j] == 0:
                    touched[nt] = j; nt += 1
                cnt[j] += 1
    return nt


@njit(cache=True)
def _votes(ip1, ix1, ip2, ix2, m, taken, rows, topk, hub):
    """(i, j, votes) for the topk most-voted free G2 nodes j of every row i."""
    n2 = ip2.shape[0] - 1
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    R = rows.shape[0]
    oi = np.empty(R * topk, np.int64); oj = np.empty(R * topk, np.int64); ov = np.empty(R * topk, np.int64)
    no = 0
    for i in rows:
        nt = _count(ip1, ix1, ip2, ix2, m, taken, i, hub, cnt, touched)
        for _s in range(topk):
            best = -1; bc = 0
            for k in range(nt):
                if cnt[touched[k]] > bc:
                    bc = cnt[touched[k]]; best = touched[k]
            if best < 0:
                break
            oi[no] = i; oj[no] = best; ov[no] = bc; no += 1
            cnt[best] = -cnt[best]                                    # hide from the next pick
        for k in range(nt):
            cnt[touched[k]] = 0
    return oi[:no], oj[:no], ov[:no]


@njit(cache=True)
def _vote_ties(ip1, ix1, ip2, ix2, m, taken, rows, hub):
    """(i, j) for ALL free j tied for row i's maximal vote count (closest degree breaks ties)."""
    n2 = ip2.shape[0] - 1
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    oi = np.empty(16, np.int64); oj = np.empty(16, np.int64); no = 0
    for i in rows:
        nt = _count(ip1, ix1, ip2, ix2, m, taken, i, hub, cnt, touched)
        di = ip1[i + 1] - ip1[i]; bv = 0; bd = 1 << 60
        for k in range(nt):
            j = touched[k]; dd = abs(ip2[j + 1] - ip2[j] - di)
            if cnt[j] > bv or (cnt[j] == bv and dd < bd):
                bv = cnt[j]; bd = dd
        for k in range(nt):
            j = touched[k]
            if cnt[j] == bv and abs(ip2[j + 1] - ip2[j] - di) == bd:
                if no == oi.shape[0]:
                    oi = np.concatenate((oi, np.empty(no, np.int64)))
                    oj = np.concatenate((oj, np.empty(no, np.int64)))
                oi[no] = i; oj[no] = j; no += 1
            cnt[j] = 0
    return oi[:no], oj[:no]


@njit(cache=True)
def _greedy(ri, cj, score, m, taken):
    """Accept candidate pairs in decreasing score, one-to-one, keeping existing matches."""
    for t in np.argsort(-score):
        i, j = ri[t], cj[t]
        if m[i] < 0 and not taken[j]:
            m[i] = j; taken[j] = True
    return m


def _taken(m, n2):
    t = np.zeros(n2, np.bool_); t[m[m >= 0]] = True
    return t


# ------------------------------------------------------------------ 2. seeds
def seeds(c1, c2, I, D, frac):
    """Greedy one-to-one matching on code similarity; keep the `frac` most confident rows
    (largest margin between best and second-best candidate) whose match is their first choice."""
    n1, k = I.shape
    ri = np.repeat(np.arange(n1), k); cj = I.ravel()
    sc = _sims(c1, c2, ri, cj, D).reshape(n1, k)
    m = _greedy(ri, cj, sc.ravel(), -np.ones(n1, np.int64), np.zeros(c2.shape[0], np.bool_))
    top = np.argsort(-sc, axis=1)
    best, second = sc[np.arange(n1), top[:, 0]], sc[np.arange(n1), top[:, 1]]
    ok = np.where(m == I[np.arange(n1), top[:, 0]])[0]              # greedy kept its first choice
    sel = ok[np.argsort(-(best - second)[ok])][:max(1, int(frac * n1))]
    s = -np.ones(n1, np.int64); s[sel] = m[sel]
    return s


# ------------------------------------------------------------------ 3. propagate
def propagate(g, m, voters, cfg):
    """Rounds of vote counting. Matched nodes vote through their image; unmatched nodes in
    `voters` (the seeds) vote through their proposed image but are not committed, so a wrong
    seed only casts lone votes. Each round accepts the strongest `step` share of pairs that
    have >= min(2, degree) votes (most votes first, code similarity breaks ties)."""
    ip1, ix1, ip2, ix2 = g["ip1"], g["ix1"], g["ip2"], g["ix2"]
    d1, d2 = g["d1"], g["d2"]
    m = m.copy()
    while True:
        vm = np.where(m >= 0, m, voters)                   # who votes, and through which image
        frontier = np.where((m < 0) & (g["A1"] @ (vm >= 0).astype(np.float32) > 0))[0]
        if len(frontier) == 0:
            break
        taken = _taken(m, g["n2"])
        ri, cj, v = _votes(ip1, ix1, ip2, ix2, vm, taken, frontier, 4, cfg["hub"])
        ok = v >= np.minimum(2, np.minimum(d1[ri], d2[cj]))
        if not ok.any():
            break
        ri, cj, v = ri[ok], cj[ok], v[ok]
        sc = v + _sims(g["c1"], g["c2"], ri, cj, g["D"])
        keep = np.argsort(-sc)[:max(1, int(np.ceil(cfg["step"] * len(sc))))]
        before = (m >= 0).sum()
        m = _greedy(ri[keep], cj[keep], sc[keep], m, taken)
        if (m >= 0).sum() == before:
            break
    return m


# ------------------------------------------------------------------ 4. complete
def complete(g, m, cfg, seed):
    """Give every unmatched node an image: votes + similarity, then maximum matching for ties."""
    ip1, ix1, ip2, ix2, n2 = g["ip1"], g["ix1"], g["ip2"], g["ix2"], g["n2"]
    free = np.where(m < 0)[0]
    if len(free):                                   # votes + similarity; code neighbours too
        taken, k = _taken(m, n2), g["I"].shape[1]
        ri, cj, v = _votes(ip1, ix1, ip2, ix2, m, taken, free, 4, cfg["hub"])
        ri = np.r_[ri, np.repeat(free, k)]; cj = np.r_[cj, g["I"][free].ravel()]
        v = np.r_[v, np.zeros(len(free) * k, np.int64)]
        m = _greedy(ri, cj, v + _sims(g["c1"], g["c2"], ri, cj, g["D"]), m, taken)
    for _ in range(3):                              # tied nodes: maximum bipartite matching
        free = np.where(m < 0)[0]
        if len(free) == 0:
            break
        ri, cj = _vote_ties(ip1, ix1, ip2, ix2, m, _taken(m, n2), free, cfg["hub"])
        if len(ri) == 0:
            break
        rows, rinv = np.unique(ri, return_inverse=True); cols, cinv = np.unique(cj, return_inverse=True)
        mm = maximum_bipartite_matching(sp.csr_matrix((np.ones(len(ri)), (rinv, cinv)),
                                                      shape=(len(rows), len(cols))), perm_type="column")
        if not (mm >= 0).any():
            break
        m[rows[mm >= 0]] = cols[mm[mm >= 0]]
    free = np.where(m < 0)[0]                       # anything left: random free G2 nodes
    left = np.where(~_taken(m, n2))[0]
    m[free] = np.random.default_rng(seed).permutation(left)[:len(free)]
    return m


# ------------------------------------------------------------------ 5. improve
@njit(cache=True)
def _kept(ip1, ix1, ip2, ix2, m, i, j, excl):
    """Edges of i (except to excl) preserved if i is mapped to j."""
    c = 0
    for p in range(ip1[i], ip1[i + 1]):
        x = ix1[p]
        if x != excl and _has_edge(ip2, ix2, j, m[x]):
            c += 1
    return c


@njit(cache=True)
def local_search(ip1, ix1, ip2, ix2, m, sweeps, hub):
    """For each node, try the 3 G2 nodes its neighbours' images point to most; move or swap
    if that preserves more edges. Repeat until a sweep gains nothing."""
    n1 = ip1.shape[0] - 1; n2 = ip2.shape[0] - 1
    inv = -np.ones(n2, np.int64)
    for i in range(n1):
        inv[m[i]] = i
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    for _ in range(sweeps):
        gained = 0
        done = np.zeros(n1, np.bool_)
        for i in range(n1):
            if done[i]:
                continue
            cur = _kept(ip1, ix1, ip2, ix2, m, i, m[i], -1)
            if cur == ip1[i + 1] - ip1[i]:
                continue
            nt = 0
            for p in range(ip1[i], ip1[i + 1]):
                x = ix1[p]
                if ip1[x + 1] - ip1[x] > hub:
                    continue
                for q in range(ip2[m[x]], ip2[m[x] + 1]):
                    j = ix2[q]
                    if cnt[j] == 0:
                        touched[nt] = j; nt += 1
                    cnt[j] += 1
            for _s in range(3):
                jp = -1; bv = cur
                for k in range(nt):
                    if cnt[touched[k]] > bv and touched[k] != m[i]:
                        bv = cnt[touched[k]]; jp = touched[k]
                if jp < 0:
                    break
                cnt[jp] = -cnt[jp]
                k2 = inv[jp]; j = m[i]
                if k2 >= 0 and done[k2]:
                    continue
                if k2 < 0:
                    gain = _kept(ip1, ix1, ip2, ix2, m, i, jp, -1) - cur
                else:
                    gain = (_kept(ip1, ix1, ip2, ix2, m, i, jp, k2) + _kept(ip1, ix1, ip2, ix2, m, k2, j, i)) \
                         - (_kept(ip1, ix1, ip2, ix2, m, i, j, k2) + _kept(ip1, ix1, ip2, ix2, m, k2, jp, i))
                if gain > 0:
                    if k2 >= 0:
                        m[k2] = j; inv[j] = k2; done[k2] = True
                    else:
                        inv[j] = -1
                    m[i] = jp; inv[jp] = i; done[i] = True; gained += gain
                    break
            for k in range(nt):
                cnt[touched[k]] = 0
        if gained == 0:
            break
    return m


@njit(cache=True)
def _conflicts(ip1, ix1, ip2, ix2, m):
    """G1 nodes whose image lies on a G2 edge that no G1 edge explains. When G2 is G1 with
    edges removed, every G2 edge comes from a G1 edge, so these nodes are misplaced."""
    inv = -np.ones(ip2.shape[0] - 1, np.int64)
    for i in range(m.shape[0]):
        inv[m[i]] = i
    bad = np.zeros(m.shape[0], np.bool_)
    for x in range(ip2.shape[0] - 1):
        for q in range(ip2[x], ip2[x + 1]):
            y = ix2[q]
            if y > x and inv[x] >= 0 and inv[y] >= 0 and not _has_edge(ip1, ix1, inv[x], inv[y]):
                bad[inv[x]] = True; bad[inv[y]] = True
    return bad


@njit(cache=True)
def _block_gain(ip1, ix1, ip2, ix2, m, c1, c2, D, rows, colidx, inblock):
    """V[a, b]: edges kept between rows[a], if mapped to the b-th block image, and the nodes
    outside the block (plus a tiny code-similarity term to break ties)."""
    B = rows.shape[0]
    V = np.zeros((B, B))
    for a in range(B):
        i = rows[a]
        for p in range(ip1[i], ip1[i + 1]):
            x = ix1[p]
            if not inblock[x]:
                for q in range(ip2[m[x]], ip2[m[x] + 1]):
                    b = colidx[ix2[q]]
                    if b >= 0:
                        V[a, b] += 1.0
        for b in range(B):
            V[a, b] += 1e-3 * _sim(c1, c2, i, m[rows[b]], D)
    return V


def repair(g, m, ec, cfg, seed):
    """Conflicting nodes often hold each other's images. Re-assign them among their own images
    exactly (Hungarian algorithm), maximising edges kept to the rest of the mapping, in
    blocks of <= 2000 nodes that are near each other (reverse Cuthill-McKee order; every
    other round a random order). A block's change is kept only if edge correctness rises."""
    ip1, ix1, ip2, ix2, n1, n2 = g["ip1"], g["ix1"], g["ip2"], g["ix2"], g["n1"], g["n2"]
    if "pos" not in g:
        g["pos"] = np.argsort(reverse_cuthill_mckee(g["A1"], symmetric_mode=True))
    rng = np.random.default_rng(seed)
    for rd in range(cfg["repair"]):
        S = np.where(_conflicts(ip1, ix1, ip2, ix2, m))[0]
        if len(S) < 2:
            break
        S = S[np.argsort(g["pos"][S])] if rd % 2 == 0 else rng.permutation(S)
        improved = False
        for b0 in range(0, len(S), 2000):
            rows = S[b0:b0 + 2000]
            inblock = np.zeros(n1, np.bool_); inblock[rows] = True
            colidx = -np.ones(n2, np.int64); colidx[m[rows]] = np.arange(len(rows))
            V = _block_gain(ip1, ix1, ip2, ix2, m, g["c1"], g["c2"], g["D"], rows, colidx, inblock)
            r, c = linear_sum_assignment(V, maximize=True)
            m2 = m.copy(); m2[rows[r]] = m[rows[c]]
            e2 = _edge_corr(ip1, ix1, ip2, ix2, m2)
            if e2 > ec + 1e-12:
                m, ec, improved = m2, e2, True
        if not improved and rd % 2 == 1:
            break
    return m, ec


def consistent_core(g, m):
    """Largest connected set of G1 nodes joined by edges that m preserves -> new seeds."""
    U = g["U1"]
    E = U[_kept_edges(g["ip2"], g["ix2"], m, U[:, 0], U[:, 1])]
    _, lab = connected_components(sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])),
                                                shape=(g["n1"], g["n1"])), directed=False)
    big = lab == np.bincount(lab).argmax()
    return np.where(big, m, -1)


@njit(cache=True)
def _kept_edges(ip2, ix2, m, u, v):
    out = np.empty(u.shape[0], np.bool_)
    for t in range(u.shape[0]):
        out[t] = _has_edge(ip2, ix2, m[u[t]], m[v[t]])
    return out


# ------------------------------------------------------------------ pipeline
def _csr(A):
    A = sp.csr_matrix(A, dtype=np.float32); A.sum_duplicates(); A.sort_indices()
    return A, A.indptr.astype(np.int64), A.indices.astype(np.int64)


def align_csr(A1, A2, seed=0, verbose=False, **kw):
    cfg = {**DEFAULTS, **kw}
    t0 = time.time()
    A1, ip1, ix1 = _csr(A1); A2, ip2, ix2 = _csr(A2)
    n1, n2, D = A1.shape[0], A2.shape[0], cfg["D"]
    assert n1 <= n2, "pass the smaller graph first (or use align_graphs)"
    d1, d2 = np.diff(ip1), np.diff(ip2)
    U = sp.triu(A1, 1).tocoo()
    g = dict(A1=A1, ip1=ip1, ix1=ix1, ip2=ip2, ix2=ix2, n1=n1, n2=n2, d1=d1, d2=d2, D=D,
             U1=np.stack([U.row, U.col], 1).astype(np.int64))
    T = {}                                         # seconds per stage
    def tick(k, t):
        T[k] = T.get(k, 0.0) + time.time() - t; return time.time()
    best = (None, -1.0)
    restarts = cfg["restarts"] if cfg["restarts"] != "auto" else (3 if n1 <= 5000 else 1)
    total = max(restarts, cfg["max_restarts"]) if cfg["min_ec"] > 0 else restarts
    for rs in range(total):                        # fresh random level vectors each time
        if rs >= restarts and best[1] >= cfg["min_ec"]:
            break                                  # extra restarts only while the best is still a failure
        t = time.time()
        b1 = encode(A1, d1, cfg["L"], cfg["K"], D, seed * 1000 + rs)          # 1. encode
        b2 = encode(A2, d2, cfg["L"], cfg["K"], D, seed * 1000 + rs)
        t = tick("encode", t)
        index = faiss.IndexBinaryFlat(D) if n2 <= 60000 else faiss.IndexBinaryHNSW(D, 32)
        index.add(b2)
        g["I"] = index.search(b1, cfg["knn"])[1]                               # 2. candidates
        g["c1"], g["c2"] = b1.view(np.uint64), b2.view(np.uint64)
        t = tick("knn", t)
        voters = seeds(g["c1"], g["c2"], g["I"], D, cfg["seed_frac"])          #    seeds
        t = tick("seeds", t)
        m = -np.ones(n1, np.int64)
        best_rs = (None, -1.0)
        for ps in range(cfg["passes"]):
            m = propagate(g, m, voters, cfg); t = tick("propagate", t)          # 3. propagate
            m = complete(g, m, cfg, seed + ps); t = tick("complete", t)        # 4. complete
            m = local_search(ip1, ix1, ip2, ix2, m, cfg["ls"], cfg["hub"]); t = tick("local_search", t)  # 5. improve
            ec = _edge_corr(ip1, ix1, ip2, ix2, m)
            if verbose:
                print(f"restart {rs} pass {ps}: edge correctness {ec:.4f}", flush=True)
            if ec <= best_rs[1]:
                break
            best_rs = (m.copy(), ec)
            if ps == 0 and ec < cfg["min_ec"] and rs < total - 1:
                break                              # seeding failed: don't refine, retry with new vectors
            voters = consistent_core(g, m); t = tick("reseed", t)              #    re-seed
            m = -np.ones(n1, np.int64)
        if best_rs[1] > best[1]:
            best = (*best_rs, g["c1"], g["c2"])
    m, ec, g["c1"], g["c2"] = best
    t = time.time()
    if ec >= cfg["min_ec"]:                                                    # hopeless matchings: repair is slow, gains ~0
        m, ec = repair(g, m, ec, cfg, seed)                                    # 6. repair
    tick("repair", t)
    if verbose:
        print("stage seconds:", {k: round(v, 1) for k, v in T.items()}, flush=True)
    return m, dict(ec=ec, secs=round(time.time() - t0, 2), stages={k: round(v, 2) for k, v in T.items()})


def align_graphs(G1, G2, seed=0, **kw):
    """Align two undirected networkx graphs (any node labels): ({G1 node: G2 node}, info).
    If G1 is the larger graph it is aligned the other way round and inverted."""
    import networkx as nx
    if G1.number_of_nodes() > G2.number_of_nodes():
        inv, info = align_graphs(G2, G1, seed, **kw)
        return {v: u for u, v in inv.items()}, info
    n1, n2 = list(G1.nodes()), list(G2.nodes())
    A = [nx.to_scipy_sparse_array(G, nodelist=nl, format="csr", dtype=np.float32) for G, nl in ((G1, n1), (G2, n2))]
    A = [((a + a.T) > 0).astype(np.float32) for a in A]
    for a in A:
        a.setdiag(0); a.eliminate_zeros()
    m, info = align_csr(A[0], A[1], seed=seed, **kw)
    return {n1[i]: n2[int(j)] for i, j in enumerate(m)}, info


if __name__ == "__main__":
    import sys
    import networkx as nx
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(0)
    mapping, info = align_graphs(nx.read_edgelist(sys.argv[1]), nx.read_edgelist(sys.argv[2]))
    out = open(sys.argv[3], "w") if len(sys.argv) > 3 else sys.stdout
    for u, v in mapping.items():
        print(f"{u}\t{v}", file=out)
    print(f"edge correctness {info['ec']:.4f}, {info['secs']} s", file=sys.stderr)