"""
hdc_align_scalable - unsupervised graph alignment that scales (binary HDC + percolation).

    from hdc_align_scalable import align_graphs, align_csr
    mapping, info = align_graphs(G1, G2)          # networkx graphs, any node labels
    mapping, info = align_graphs(G1, G2_noisy, noise="removal")   # if G2 = G1 minus edges
    m, info = align_csr(A1, A2)                   # scipy CSR adjacency, m[i] = G2 node of G1 node i

    python hdc_align_scalable.py g1.edgelist g2.edgelist out.tsv

Requirements: numpy, scipy, numba, faiss-cpu (networkx only for align_graphs / CLI).
Nothing is n1 x n2: memory and time grow ~ linearly in edges (plus sum deg^2 for
triangle/square counting and percolation, with hubs capped).

Pipeline
 1. Exact structural features (numba): degree, triangles, 4-cycles, k-core, clustering,
    walk counts A^k 1; small graphs (n <= 2500) also closed non-backtracking walks 4..12.
 2. Binary HD codes. Per feature: rank-normalised level hypervector bound to a role
    vector, bundled; k-hop bundles tagged by permutation rho^k. The encoding is linear in
    the k-hop level histograms H_k = A^k onehot(levels), so codes are produced per row
    block as sign(sum_k rho^k(H_k B)/||H_k B||), bit-packed: D = 4096 bits/node up to 5k nodes,
    1024 above (small graphs need the lower SimHash noise). Sign of a
    random projection = SimHash, so Hamming distance estimates the kernel angle.
 3. GRAMPA spectral similarity (Fan, Mao, Wu, Xu 2019) WITHOUT eigendecomposition:
    1/(x^2+eta^2) = (1/eta) int e^{-eta t} cos(xt) dt turns it into an inner product of
    continuous-time quantum-walk embeddings psi(t) = exp(-iAt) 1, sampled below Nyquist and
    SVD-compressed to <= 64 dims (correlation with exact GRAMPA = 1.0000 on tests).
 4. Candidates: FAISS binary Hamming k-NN + inner-product k-NN on the walk embedding
    (exact below 60k nodes, HNSW above). Seeds: greedy matching on the combined score,
    most confident pairs.
 5. Percolation graph matching with ExpandWhenStuck (Kazemi, Hassani, Grossglauser 2015)
    in numba on open-addressing hash tables + an array heap with stale-entry compaction;
    best-first, work-budgeted ExpandWhenStuck; hub pairs (deg_a*deg_b > 1e6, or > 3e4 above
    5k nodes: -42% memory for -0.3 points) do not spread.
 Size presets: n <= 5000 -> D=4096, 3 restarts, free re-percolation; larger -> D=1024,
    1 restart, rigid patch fixed (11x faster on AstroPh for -0.2 points).
 6. Tie-aware completion: unmatched nodes take ALL tied best vote candidates and are
    placed by maximum-cardinality matching (Hopcroft-Karp), e.g. leaves of a hub onto the
    leaves of its image (email-enron: 49% -> 93% correct up to symmetry).
 7. Conflict-driven repair (default 10 rounds): nodes touching G2 edges that no G1 edge
    explains are re-matched exactly (Hungarian) against the fixed rest, in locality-ordered
    blocks of <= 2000 nodes; a block is kept only if edge correctness rises.
 8. noise="removal" (opt-in): if G2 is known to be G1 with edges removed, candidate pairs
    with deg_G2 > deg_G1 are excluded everywhere (seeds, percolation, completion, search).
 9. Completion, exact sparse assignment re-matching on votes (LAPJVsp), pairwise-swap
    local search; repeated passes with the largest rigid patch fixed; restarts with fresh
    HD bases; the result with highest edge correctness (no ground truth needed) wins.
"""

EMPTY = -1

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401
from scipy.stats import rankdata
import numba as nb
from numba import njit
from numba.typed import Dict, List
import faiss

I64 = nb.types.int64


# ============================== numba kernels ==============================
@njit(cache=True)
def _tri_sq(ip, ix, n):
    tri = np.zeros(n, np.int64); sq = np.zeros(n, np.int64)
    stamp = np.zeros(n, np.int64); cnt = np.zeros(n, np.int64); touched = np.empty(n, np.int64)
    for v in range(n):
        for p in range(ip[v], ip[v + 1]):
            stamp[ix[p]] = v + 1
        nt = 0; t = 0
        for p in range(ip[v], ip[v + 1]):
            u = ix[p]
            for q in range(ip[u], ip[u + 1]):
                w = ix[q]
                if w == v:
                    continue
                if stamp[w] == v + 1:
                    t += 1
                if cnt[w] == 0:
                    touched[nt] = w; nt += 1
                cnt[w] += 1
        s = 0
        for k in range(nt):
            c = cnt[touched[k]]; s += c * (c - 1) // 2; cnt[touched[k]] = 0
        tri[v] = t // 2; sq[v] = s
    return tri, sq


@njit(cache=True)
def _core_number(ip, ix, n):
    deg = (ip[1:] - ip[:-1]).copy()
    md = 0
    for v in range(n):
        md = max(md, deg[v])
    bins = np.zeros(md + 1, np.int64)
    for v in range(n):
        bins[deg[v]] += 1
    start = 0
    for d in range(md + 1):
        num = bins[d]; bins[d] = start; start += num
    pos = np.empty(n, np.int64); vert = np.empty(n, np.int64)
    for v in range(n):
        pos[v] = bins[deg[v]]; vert[pos[v]] = v; bins[deg[v]] += 1
    for d in range(md, 0, -1):
        bins[d] = bins[d - 1]
    bins[0] = 0
    for i in range(n):
        v = vert[i]
        for p in range(ip[v], ip[v + 1]):
            u = ix[p]
            if deg[u] > deg[v]:
                du = deg[u]; pu = pos[u]; pw = bins[du]; w = vert[pw]
                if u != w:
                    pos[u] = pw; vert[pu] = w; pos[w] = pu; vert[pw] = u
                bins[du] += 1; deg[u] -= 1
    return deg


@njit(cache=True, inline="always")
def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def _score(c1, c2, p1, p2, tp, i, j):
    """Stage-1 similarity: z(HD Hamming cosine) + gw * z(GRAMPA via quantum-walk embedding)."""
    s = 0
    for w in range(c1.shape[1]):
        s += _popcount64(c1[i, w] ^ c2[j, w])
    z = ((1.0 - 2.0 * s / tp[0]) - tp[1]) / tp[2]
    if tp[5] != 0.0:
        g = 0.0
        for k in range(p1.shape[1]):
            g += p1[i, k] * p2[j, k]
        z += tp[5] * (g - tp[3]) / tp[4]
    return z


@njit(cache=True)
def _tie(c1, c2, p1, p2, tp, i, j):
    return 0.9 / (1.0 + np.exp(-_score(c1, c2, p1, p2, tp, i, j) / 2.0))


@njit(cache=True, inline="always")
def _has_edge(ip, ix, u, v):
    lo = ip[u]; hi = ip[u + 1]
    while lo < hi:
        mid = (lo + hi) >> 1
        x = ix[mid]
        if x == v:
            return True
        if x < v:
            lo = mid + 1
        else:
            hi = mid
    return False


@njit(cache=True)
def _spread(a, b, ip1, ix1, ip2, ix2, m1, m2, marks, used, heap, c1, c2, p1, p2, tp, r, cap, n2):
    key = a * n2 + b
    if key in used:
        return
    used[key] = 1
    da = ip1[a + 1] - ip1[a]; db = ip2[b + 1] - ip2[b]
    if da * db > cap:
        return
    for p in range(ip1[a], ip1[a + 1]):
        i = ix1[p]
        if m1[i] >= 0:
            continue
        for q in range(ip2[b], ip2[b + 1]):
            j = ix2[q]
            if m2[j] >= 0:
                continue
            k = i * n2 + j
            v = marks.get(k, 0) + 1
            marks[k] = v
            if v >= r:
                heap.append((-(v + _tie(c1, c2, p1, p2, tp, i, j)), i, j))
                # sift up (manual heap to keep numba typing simple)
                c = len(heap) - 1
                while c > 0:
                    par = (c - 1) >> 1
                    if heap[par][0] <= heap[c][0]:
                        break
                    tmp = heap[par]; heap[par] = heap[c]; heap[c] = tmp
                    c = par


@njit(cache=True)
def _heappop(heap):
    last = heap.pop()
    if len(heap) == 0:
        return last
    top = heap[0]; heap[0] = last
    c = 0; n = len(heap)
    while True:
        l = 2 * c + 1
        if l >= n:
            break
        s = l
        if l + 1 < n and heap[l + 1][0] < heap[l][0]:
            s = l + 1
        if heap[c][0] <= heap[s][0]:
            break
        tmp = heap[c]; heap[c] = heap[s]; heap[s] = tmp
        c = s
    return top


@njit(cache=True)
def _percolate(ip1, ix1, ip2, ix2, s1, s2, c1, c2, p1, p2, tp, r, max_expand, cap, budget):
    n1 = ip1.shape[0] - 1; n2 = ip2.shape[0] - 1
    m1 = -np.ones(n1, np.int64); m2 = -np.ones(n2, np.int64)
    marks = Dict.empty(key_type=I64, value_type=I64)
    used = Dict.empty(key_type=I64, value_type=I64)
    heap = List()
    heap.append((0.0, np.int64(0), np.int64(0))); heap.pop()
    for t in range(s1.shape[0]):
        _spread(s1[t], s2[t], ip1, ix1, ip2, ix2, m1, m2, marks, used, heap, c1, c2, p1, p2, tp, r, cap, n2)
    expand = 0
    while True:
        while len(heap) > 0:
            negs, i, j = _heappop(heap)
            if m1[i] >= 0 or m2[j] >= 0:
                continue
            v = marks[i * n2 + j]
            if abs(-negs - (v + _tie(c1, c2, p1, p2, tp, i, j))) > 1e-9:
                continue                                  # stale entry
            m1[i] = j; m2[j] = i
            _spread(i, j, ip1, ix1, ip2, ix2, m1, m2, marks, used, heap, c1, c2, p1, p2, tp, r, cap, n2)
        if expand >= max_expand:
            break
        expand += 1
        # ExpandWhenStuck with a work budget: candidate re-seeds are the free neighbour
        # pairs of matched pairs; spread them best-first (marks + stage-1 tie) until the
        # budget (in mark updates) is used. Unlimited budget = Kazemi et al.'s full EWS.
        ca = List(); cb = List(); cs = List()
        for i in range(n1):
            if m1[i] < 0:
                continue
            j = m1[i]
            for p in range(ip1[i], ip1[i + 1]):
                a = ix1[p]
                if m1[a] >= 0:
                    continue
                for q in range(ip2[j], ip2[j + 1]):
                    b = ix2[q]
                    if m2[b] >= 0 or (a * n2 + b) in used:
                        continue
                    ca.append(a); cb.append(b)
                    cs.append(marks.get(a * n2 + b, 0) + _tie(c1, c2, p1, p2, tp, a, b))
        if len(ca) == 0:
            break
        scs = np.empty(len(cs))
        for t in range(len(cs)):
            scs[t] = cs[t]
        order = np.argsort(-scs)
        work = 0.0; new = 0
        for t in order:
            a = ca[t]; b = cb[t]
            if m1[a] >= 0 or m2[b] >= 0 or (a * n2 + b) in used:
                continue
            _spread(a, b, ip1, ix1, ip2, ix2, m1, m2, marks, used, heap, c1, c2, p1, p2, tp, r, cap, n2)
            new += 1
            work += (ip1[a + 1] - ip1[a]) * (ip2[b + 1] - ip2[b])
            if work > budget:
                break
        if new == 0:
            break
    return m1, len(marks)


@njit(cache=True)
def _vote_candidates(ip1, ix1, ip2, ix2, m, rows, dcap, topk, n2, dc=False):
    """For each row i: the topk G2 nodes j by #neighbours x of i with m[x] ~ j
    (voters x with deg > dcap skipped). Returns (cand, votes) arrays rows x topk (-1 pad)."""
    R = rows.shape[0]
    cand = -np.ones((R, topk), np.int64); vote = np.zeros((R, topk), np.int64)
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    for t in range(R):
        i = rows[t]; nt = 0
        for p in range(ip1[i], ip1[i + 1]):
            x = ix1[p]; y = m[x]
            if y < 0 or ip1[x + 1] - ip1[x] > dcap:
                continue
            for q in range(ip2[y], ip2[y + 1]):
                j = ix2[q]
                if dc and (ip2[j + 1] - ip2[j]) > (ip1[i + 1] - ip1[i]):
                    continue
                if cnt[j] == 0:
                    touched[nt] = j; nt += 1
                cnt[j] += 1
        # partial selection of topk
        for s in range(topk):
            best = -1; bv = 0
            for k in range(nt):
                j = touched[k]
                if cnt[j] > bv:
                    bv = cnt[j]; best = j
            if best < 0:
                break
            cand[t, s] = best; vote[t, s] = bv; cnt[best] = -cnt[best]   # hide
        for k in range(nt):
            cnt[touched[k]] = 0
    return cand, vote


@njit(cache=True)
def _greedy_match(ri, cj, score, n1, n2, m_init):
    """Greedy max-weight matching over candidate pairs sorted by score desc;
    pairs already in m_init (>=0) are kept fixed."""
    m = m_init.copy()
    taken = np.zeros(n2, np.bool_)
    for i in range(n1):
        if m[i] >= 0:
            taken[m[i]] = True
    order = np.argsort(-score)
    for t in order:
        i = ri[t]; j = cj[t]
        if m[i] < 0 and not taken[j]:
            m[i] = j; taken[j] = True
    return m


@njit(cache=True)
def _fill_rest(m, n2, seed):
    taken = np.zeros(n2, np.bool_)
    for i in range(m.shape[0]):
        if m[i] >= 0:
            taken[m[i]] = True
    free = np.where(~taken)[0]
    np.random.seed(seed)
    free = free[np.random.permutation(free.shape[0])]
    k = 0
    for i in range(m.shape[0]):
        if m[i] < 0:
            m[i] = free[k]; k += 1
    return m


@njit(cache=True)
def _edge_corr(ip1, ix1, ip2, ix2, m):
    tot = 0; ok = 0
    for u in range(ip1.shape[0] - 1):
        for p in range(ip1[u], ip1[u + 1]):
            v = ix1[p]
            if v > u:
                tot += 1
                if _has_edge(ip2, ix2, m[u], m[v]):
                    ok += 1
    return ok / max(tot, 1)


@njit(cache=True)
def _cnt(ip1, ix1, ip2, ix2, m, i, j, excl):
    c = 0
    for p in range(ip1[i], ip1[i + 1]):
        x = ix1[p]
        if x == excl:
            continue
        if _has_edge(ip2, ix2, j, m[x]):
            c += 1
    return c


@njit(cache=True)
def _local_search(ip1, ix1, ip2, ix2, m, sweeps, cands, dcap, dc=False):
    n1 = ip1.shape[0] - 1; n2 = ip2.shape[0] - 1
    inv = -np.ones(n2, np.int64)
    for i in range(n1):
        inv[m[i]] = i
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    for sw in range(sweeps):
        gained = 0
        stamp = np.zeros(n1, np.bool_)
        for i in range(n1):
            if stamp[i]:
                continue
            cur = _cnt(ip1, ix1, ip2, ix2, m, i, m[i], -1)
            if cur == ip1[i + 1] - ip1[i]:
                continue                                    # all edges preserved
            nt = 0
            for p in range(ip1[i], ip1[i + 1]):
                x = ix1[p]
                if ip1[x + 1] - ip1[x] > dcap:
                    continue
                y = m[x]
                for q in range(ip2[y], ip2[y + 1]):
                    j = ix2[q]
                    if cnt[j] == 0:
                        touched[nt] = j; nt += 1
                    cnt[j] += 1
            for s in range(cands):
                best = -1; bv = cur
                for k in range(nt):
                    jj = touched[k]
                    if cnt[jj] > bv and jj != m[i]:
                        bv = cnt[jj]; best = jj
                if best < 0:
                    break
                cnt[best] = -cnt[best]
                jp = best; k2 = inv[jp]; j = m[i]
                if k2 >= 0 and stamp[k2]:
                    continue
                if dc and ((ip2[jp + 1] - ip2[jp]) > (ip1[i + 1] - ip1[i]) or
                           (k2 >= 0 and (ip2[j + 1] - ip2[j]) > (ip1[k2 + 1] - ip1[k2]))):
                    continue
                if k2 < 0:
                    d = _cnt(ip1, ix1, ip2, ix2, m, i, jp, -1) - cur
                else:
                    d = (_cnt(ip1, ix1, ip2, ix2, m, i, jp, k2) + _cnt(ip1, ix1, ip2, ix2, m, k2, j, i)) \
                        - (_cnt(ip1, ix1, ip2, ix2, m, i, j, k2) + _cnt(ip1, ix1, ip2, ix2, m, k2, jp, i))
                if d > 0:
                    if k2 >= 0:
                        m[k2] = j; inv[j] = k2; stamp[k2] = True
                    else:
                        inv[j] = -1
                    m[i] = jp; inv[jp] = i; stamp[i] = True; gained += d
                    break
            for k in range(nt):
                cnt[touched[k]] = 0
        if gained == 0:
            break
    return m


# ============================== features & codes ==============================
def csr_parts(A):
    A = A.tocsr().astype(np.float32)
    A.sum_duplicates(); A.sort_indices()
    return A, A.indptr.astype(np.int64), A.indices.astype(np.int64)


def nb_cycles_dense(A, kmax):
    Ad = A.toarray().astype(np.float64); n = Ad.shape[0]
    deg = Ad.sum(1); Dm1 = np.diag(deg - 1.0)
    Ak_2, Ak_1 = Ad, Ad @ Ad - np.diag(deg)
    out = {}
    for k in range(3, kmax + 1):
        Ak = Ak_1 @ Ad - Ak_2 @ Dm1
        if k >= 4:
            out[f"nb{k}"] = np.diag(Ak).copy()
        Ak_2, Ak_1 = Ak_1, Ak
    return out


def node_features(A, ip, ix, cfg):
    n = A.shape[0]
    deg = (ip[1:] - ip[:-1]).astype(np.float64)
    tri, sq = _tri_sq(ip, ix, n)
    core = _core_number(ip, ix, n)
    f = {"degree": deg, "triangles": tri.astype(float), "squares": sq.astype(float),
         "core": core.astype(float), "clust": 2.0 * tri / np.maximum(deg * (deg - 1), 1)}
    w = deg
    for k in range(2, cfg["walks"] + 1):
        w = A @ w; f[f"w{k}"] = w.astype(np.float64)
    if n <= cfg["cycles_max_n"]:
        f.update(nb_cycles_dense(A, cfg["cycles_kmax"]))
    return f


def levels(vals, L):
    r = rankdata(vals, method="average") - 1.0
    return np.minimum((r / max(len(vals) - 1, 1) * L).astype(np.int64), L - 1)


def level_basis(rng, L, D):
    base, flips = rng.choice([-1.0, 1.0], D), rng.permutation(D)
    out, cur, step = [], base.copy(), D // (2 * (L - 1))
    for i in range(L):
        out.append(cur.copy())
        cur[flips[i * step:(i + 1) * step]] *= -1
    return np.array(out)


def make_basis(rng, F, L, D):
    """Stacked role (x) level hypervectors: (F*L) x D, entries +-1."""
    B = np.empty((F * L, D), np.float32)
    for f in range(F):
        role = rng.choice([-1.0, 1.0], D)
        B[f * L:(f + 1) * L] = level_basis(rng, L, D) * role
    return B


def level_hists(A, lev, L, K):
    """H_k = A^k onehot(levels): n x (F*L). k=0 sparse, k>=1 dense float32."""
    n, F = lev.shape
    cols = (np.arange(F)[None, :] * L + lev).ravel()
    H0 = sp.csr_matrix((np.ones(n * F, np.float32), (np.repeat(np.arange(n), F), cols)), shape=(n, F * L))
    Hs = [H0]
    H = H0
    for k in range(1, K + 1):
        H = A @ H
        H = H.toarray() if sp.issparse(H) else H
        Hs.append(np.asarray(H, np.float32))
    return Hs


def hd_codes(Hs, B, block=8192):
    """Binary HD codes: sign( sum_k rho^k( H_k B / ||H_k B|| ) ), packed bits (n x D/8 uint8)."""
    n = Hs[0].shape[0]; D = B.shape[1]
    G = B @ B.T
    Bks, norms = [], []
    for k, H in enumerate(Hs):
        HG = H @ G
        HG = np.asarray(HG)
        q = np.asarray(H.multiply(HG).sum(1)).ravel() if sp.issparse(H) else (HG * H).sum(1)
        norms.append(np.sqrt(np.maximum(q, 0)) + 1e-9)
        Bks.append(np.roll(B, k, axis=1))
    out = np.empty((n, D // 8), np.uint8)
    for r0 in range(0, n, block):
        r1 = min(n, r0 + block)
        Z = np.zeros((r1 - r0, D), np.float32)
        for H, nr, Bk in zip(Hs, norms, Bks):
            Hb = H[r0:r1]
            Hb = Hb.toarray() if sp.issparse(Hb) else Hb
            Z += (Hb / nr[r0:r1, None]) @ Bk
        out[r0:r1] = np.packbits(Z > 0, axis=1)
    return out


def knn_hamming(codes_db, codes_q, k, D, hnsw_n):
    if codes_db.shape[0] > hnsw_n:
        index = faiss.IndexBinaryHNSW(D, 32)
        index.hnsw.efSearch = max(64, 2 * k)
    else:
        index = faiss.IndexBinaryFlat(D)
    index.add(codes_db)
    dist, idx = index.search(codes_q, k)
    return dist, idx


# ============================== pipeline ==============================
DEFAULTS = dict(D="auto", L=40, K=2, walks=4, cycles_max_n=2500, cycles_kmax=12,
                feats=None, knn=8, seed_frac=0.1, perc_r=2, max_expand=20, spread_cap="auto",
                vote_dcap=1000, vote_topk=4, polish=10, ls=30, ls_cands=3, passes=6,
                restarts="auto", hnsw_n=60000, gw=0.5, geta=0.5, gknn=8, seed_mode="greedy", ews_budget=20.0, qw_dim=64, lap=False, fix_patch="auto", qw_norm="mean", tie_match=True, tie_cap=4096, noise="unknown", repair=10, repair_chunk=2000, repair_expand=False, perc_weight=False)


@njit(cache=True)
def _vote_ties(ip1, ix1, ip2, ix2, m, rows, taken, dcap, cap, n2, dc=False):
    """For each row i: ALL free G2 nodes j with the maximal vote count (>=1) from i's matched
    neighbours, preferring the smallest degree difference; at most `cap` per row."""
    R = rows.shape[0]
    oi = np.empty(R * 16, np.int64); oj = np.empty(R * 16, np.int64); no = 0
    cnt = np.zeros(n2, np.int64); touched = np.empty(n2, np.int64)
    for t in range(R):
        i = rows[t]; nt = 0
        di = ip1[i + 1] - ip1[i]
        for p in range(ip1[i], ip1[i + 1]):
            x = ix1[p]; y = m[x]
            if y < 0 or ip1[x + 1] - ip1[x] > dcap:
                continue
            for q in range(ip2[y], ip2[y + 1]):
                j = ix2[q]
                if taken[j]:
                    continue
                if dc and (ip2[j + 1] - ip2[j]) > di:
                    continue
                if cnt[j] == 0:
                    touched[nt] = j; nt += 1
                cnt[j] += 1
        bv = 0; bd = 1 << 60
        for k in range(nt):
            j = touched[k]; dd = abs((ip2[j + 1] - ip2[j]) - di)
            if cnt[j] > bv or (cnt[j] == bv and dd < bd):
                bv = cnt[j]; bd = dd
        c = 0
        for k in range(nt):
            j = touched[k]
            if cnt[j] == bv and abs((ip2[j + 1] - ip2[j]) - di) == bd and c < cap:
                if no == oi.shape[0]:
                    oi2 = np.empty(2 * no, np.int64); oi2[:no] = oi; oi = oi2
                    oj2 = np.empty(2 * no, np.int64); oj2[:no] = oj; oj = oj2
                oi[no] = i; oj[no] = j; no += 1; c += 1
        for k in range(nt):
            cnt[touched[k]] = 0
    return oi[:no], oj[:no]


def _tie_match(st, m, cfg):
    """Maximum-cardinality matching (Hopcroft-Karp) of free G1 nodes onto free G2 nodes over
    their tied best vote candidates. Fixes many-way ties, e.g. the leaves of a hub."""
    from scipy.sparse.csgraph import maximum_bipartite_matching
    n1, n2 = st["n1"], st["n2"]
    for _ in range(3):
        free = np.where(m < 0)[0]
        if len(free) == 0:
            break
        taken = np.zeros(n2, np.bool_); taken[m[m >= 0]] = True
        ri, cj = _vote_ties(st["ip1"], st["ix1"], st["ip2"], st["ix2"], m, free, taken,
                            cfg["vote_dcap"], cfg["tie_cap"], n2, st["dc"])
        if len(ri) == 0:
            break
        rows, rinv = np.unique(ri, return_inverse=True)
        cols, cinv = np.unique(cj, return_inverse=True)
        B = sp.csr_matrix((np.ones(len(ri), np.int8), (rinv, cinv)), shape=(len(rows), len(cols)))
        mm = maximum_bipartite_matching(B, perm_type="column")
        ok = mm >= 0
        if not ok.any():
            break
        m = m.copy(); m[rows[ok]] = cols[mm[ok]]
    return m


def _complete(st, m, I12, cfg, seed):
    """Fill unmatched G1 nodes: greedy on (votes from matched neighbours + Hamming sim)."""
    ip1, ix1, ip2, ix2, n1, n2 = st["ip1"], st["ix1"], st["ip2"], st["ix2"], st["n1"], st["n2"]
    c1, c2, p1, p2, tp = st["c1"], st["c2"], st["p1"], st["p2"], st["tp"]
    free = np.where(m < 0)[0]
    if len(free):
        cand, vote = _vote_candidates(ip1, ix1, ip2, ix2, m, free, cfg["vote_dcap"], cfg["vote_topk"], n2, st["dc"])
        ri = np.concatenate([np.repeat(free, cand.shape[1]), np.repeat(free, I12.shape[1])])
        cj = np.concatenate([cand.ravel(), I12[free].ravel()])
        vt = np.concatenate([vote.ravel(), np.zeros(I12[free].size, np.int64)]).astype(np.float64)
        ok = cj >= 0
        if st["dc"]:
            ok &= st["d2"][np.maximum(cj, 0)] <= st["d1"][ri]
        ri, cj, vt = ri[ok], cj[ok], vt[ok]
        sc = vt + _ties(c1, c2, p1, p2, tp, ri, cj)
        m = _greedy_match(ri, cj, sc, n1, n2, m)
    if cfg["tie_match"]:
        m = _tie_match(st, m, cfg)          # only the nodes greedy completion could not place
    return _fill_rest(m, n2, seed)


@njit(cache=True)
def _ties(c1, c2, p1, p2, tp, ri, cj):
    out = np.empty(ri.shape[0])
    for t in range(ri.shape[0]):
        out[t] = _tie(c1, c2, p1, p2, tp, ri[t], cj[t])
    return out


@njit(cache=True)
def _scores(c1, c2, p1, p2, tp, ri, cj):
    out = np.empty(ri.shape[0])
    for t in range(ri.shape[0]):
        out[t] = _score(c1, c2, p1, p2, tp, ri[t], cj[t])
    return out


def _polish(st, m, cfg):
    """Vote re-matching: rematch every node greedily on votes(+tie); keep while EC improves."""
    ip1, ix1, ip2, ix2, n1, n2 = st["ip1"], st["ix1"], st["ip2"], st["ix2"], st["n1"], st["n2"]
    c1, c2, p1, p2, tp = st["c1"], st["c2"], st["p1"], st["p2"], st["tp"]
    ec = _edge_corr(ip1, ix1, ip2, ix2, m)
    rows = np.arange(n1)
    for _ in range(cfg["polish"]):
        cand, vote = _vote_candidates(ip1, ix1, ip2, ix2, m, rows, cfg["vote_dcap"], cfg["vote_topk"], n2, st["dc"])
        ri = np.repeat(rows, cand.shape[1]); cj = cand.ravel(); vt = vote.ravel().astype(np.float64)
        ok = cj >= 0
        ri, cj, vt = ri[ok], cj[ok], vt[ok]
        sc = vt + 0.1 * _ties(c1, c2, p1, p2, tp, ri, cj)
        m2 = _greedy_match(ri, cj, sc, n1, n2, -np.ones(n1, np.int64))
        m2 = _complete(st, np.where(m2 >= 0, m2, -1), st["I12"], cfg, 0)
        e2 = _edge_corr(ip1, ix1, ip2, ix2, m2)
        if e2 <= ec:
            break
        m, ec = m2, e2
    return m, ec


@njit(cache=True)
def _cur_votes(ip1, ix1, ip2, ix2, m):
    out = np.empty(m.shape[0], np.int64)
    for i in range(m.shape[0]):
        out[i] = _cnt(ip1, ix1, ip2, ix2, m, i, m[i], -1)
    return out


def _polish_lap(st, m, cfg):
    """Vote re-matching solved exactly (LAPJVsp) on a sparse candidate graph that always
    contains the current matching (so a perfect matching exists)."""
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    ip1, ix1, ip2, ix2, n1, n2 = st["ip1"], st["ix1"], st["ip2"], st["ix2"], st["n1"], st["n2"]
    c1, c2, p1, p2, tp = st["c1"], st["c2"], st["p1"], st["p2"], st["tp"]
    ec = _edge_corr(ip1, ix1, ip2, ix2, m)
    rows = np.arange(n1)
    I_all = st["I12"]
    for _ in range(cfg["polish"]):
        cand, vote = _vote_candidates(ip1, ix1, ip2, ix2, m, rows, cfg["vote_dcap"], cfg["vote_topk"], n2, st["dc"])
        cv = _cur_votes(ip1, ix1, ip2, ix2, m)
        ri = np.concatenate([np.repeat(rows, cand.shape[1]), rows, np.repeat(rows, I_all.shape[1])])
        cj = np.concatenate([cand.ravel(), m, I_all.ravel()])
        vt = np.concatenate([vote.ravel(), cv, np.zeros(I_all.size, np.int64)]).astype(np.float64)
        ok = cj >= 0
        ri, cj, vt = ri[ok], cj[ok], vt[ok]
        key = ri * n2 + cj
        order = np.lexsort((-vt, key)); key, ri, cj, vt = key[order], ri[order], cj[order], vt[order]
        first = np.r_[True, key[1:] != key[:-1]]
        ri, cj, vt = ri[first], cj[first], vt[first]
        sc = vt + 0.1 * _ties(c1, c2, p1, p2, tp, ri, cj) + 1.0
        M = sp.csr_matrix((sc, (ri, cj)), shape=(n1, n2))
        try:
            r_, c_ = min_weight_full_bipartite_matching(M, maximize=True)
        except ValueError:
            return _polish(st, m, cfg)
        m2 = np.empty(n1, np.int64); m2[r_] = c_
        e2 = _edge_corr(ip1, ix1, ip2, ix2, m2)
        if e2 <= ec:
            break
        m, ec = m2, e2
    return m, ec


def _giant_patch(st, m):
    ip1, ix1, ip2, ix2, n1 = st["ip1"], st["ix1"], st["ip2"], st["ix2"], st["n1"]
    U = st["U1"]
    keep = _edge_ok(ip2, ix2, m, U[:, 0], U[:, 1])
    Ek = U[keep]
    C = sp.csr_matrix((np.ones(len(Ek)), (Ek[:, 0], Ek[:, 1])), shape=(n1, n1))
    _, lab = sp.csgraph.connected_components(C, directed=False)
    big = np.bincount(lab).argmax()
    a1 = np.where(lab == big)[0]
    return a1, m[a1]


@njit(cache=True)
def _edge_ok(ip2, ix2, m, u, v):
    out = np.empty(u.shape[0], np.bool_)
    for t in range(u.shape[0]):
        out[t] = _has_edge(ip2, ix2, m[u[t]], m[v[t]])
    return out


def _seeds(st, I_all, frac, mode):
    """Seeds from candidate pairs scored by the combined stage-1 score."""
    n1 = st["n1"]
    ri = np.repeat(np.arange(n1), I_all.shape[1]); cj = I_all.ravel()
    ok = cj >= 0; ri, cj = ri[ok], cj[ok]
    if st["dc"]:
        ok = st["d2"][cj] <= st["d1"][ri]; ri, cj = ri[ok], cj[ok]
    sc = _scores(st["c1"], st["c2"], st["p1"], st["p2"], st["tp"], ri, cj)
    # best and second-best per row
    order = np.lexsort((-sc, ri))
    ri, cj, sc = ri[order], cj[order], sc[order]
    first = np.r_[True, ri[1:] != ri[:-1]]
    b_i, b_j, b_s = ri[first], cj[first], sc[first]
    idx = np.where(first)[0]
    second = np.full(len(idx), -np.inf)
    has2 = (idx + 1 < len(ri)) & (np.r_[idx[1:], len(ri)] - idx > 1)
    second[has2] = sc[idx[has2] + 1]
    conf = b_s - second
    if mode == "greedy":
        m = _greedy_match(ri, cj, sc, n1, st["n2"], -np.ones(n1, np.int64))
        okm = m[b_i] == b_j          # keep rows whose greedy match is their best candidate
        cand = np.where(okm)[0]
    else:                            # mutual best over reverse best
        best_for_j = {}
        for i, j, v in zip(b_i, b_j, b_s):
            if v > best_for_j.get(j, (-np.inf, -1))[0]:
                best_for_j[j] = (v, i)
        cand = np.array([t for t, (i, j) in enumerate(zip(b_i, b_j)) if best_for_j[j][1] == i], np.int64)
    k = max(1, int(frac * n1))
    sel = cand[np.argsort(-conf[cand])][:k]
    return b_i[sel].astype(np.int64), b_j[sel].astype(np.int64)


@njit(cache=True)
def _viol_count(ip1, ix1, ip2, ix2, inv, n1):
    """Per G1 node: number of G2 edges at its image that do NOT map back onto a G1 edge."""
    cnt = np.zeros(n1, np.int64)
    for a in range(ip2.shape[0] - 1):
        u = inv[a]
        if u < 0:
            continue
        for q in range(ip2[a], ip2[a + 1]):
            b = ix2[q]
            if b <= a:
                continue
            v = inv[b]
            if v < 0:
                continue
            if not _has_edge(ip1, ix1, u, v):
                cnt[u] += 1; cnt[v] += 1
    return cnt


@njit(cache=True)
def _block_votes(ip1, ix1, ip2, ix2, m, inB, rows, colidx):
    """V[a, b] = edges preserved between block node rows[a] (mapped to block image b) and the
    fixed (non-block) part of the mapping."""
    B = rows.shape[0]
    V = np.zeros((B, B))
    for t in range(B):
        i = rows[t]
        for p in range(ip1[i], ip1[i + 1]):
            x = ix1[p]
            if inB[x]:
                continue
            y = m[x]
            if y < 0:
                continue
            for q in range(ip2[y], ip2[y + 1]):
                c = colidx[ix2[q]]
                if c >= 0:
                    V[t, c] += 1.0
    return V


@njit(cache=True)
def _block_ties(c1, c2, p1, p2, tp, rows, imgs):
    B = rows.shape[0]
    T = np.empty((B, B))
    for a in range(B):
        for b in range(B):
            T[a, b] = _tie(c1, c2, p1, p2, tp, rows[a], imgs[b])
    return T


def _repair(st, m, cfg, seed):
    """Conflict-driven exact repair: nodes touching G2 edges that are not explained by G1 edges
    are re-matched exactly (Hungarian) against the fixed rest, in locality-ordered blocks."""
    from scipy.optimize import linear_sum_assignment
    ip1, ix1, ip2, ix2, n1, n2 = st["ip1"], st["ix1"], st["ip2"], st["ix2"], st["n1"], st["n2"]
    ec = _edge_corr(ip1, ix1, ip2, ix2, m)
    rng = np.random.default_rng(seed)
    if "rcm_pos" not in st:
        A = sp.csr_matrix((np.ones(len(ix1), np.int8), ix1, ip1), shape=(n1, n1))
        order = sp.csgraph.reverse_cuthill_mckee(A, symmetric_mode=True)
        pos = np.empty(n1, np.int64); pos[order] = np.arange(n1); st["rcm_pos"] = pos
    pos = st["rcm_pos"]
    Bmax = cfg["repair_chunk"]
    for rd in range(cfg["repair"]):
        inv = -np.ones(n2, np.int64); inv[m] = np.arange(n1)
        S = np.where(_viol_count(ip1, ix1, ip2, ix2, inv, n1) > 0)[0]
        if len(S) < 2:
            break
        if cfg["repair_expand"]:                                  # + low-degree G1 neighbours of S
            d1 = st["d1"]
            nb = np.concatenate([ix1[ip1[v]:ip1[v + 1]] for v in S if d1[v] <= 50] or [np.zeros(0, np.int64)])
            S = np.union1d(S, nb[d1[nb] <= 50])
        if rd % 2 == 0:
            S = S[np.argsort(pos[S])]                          # graph-local blocks
            off = 0 if rd % 4 == 0 else Bmax // 2                # shift block borders
        else:
            S = rng.permutation(S); off = 0
        starts = [0] + list(range(off, len(S), Bmax))[1 if off == 0 else 0:] if off else list(range(0, len(S), Bmax))
        improved = False
        bounds = sorted(set([0] + [s for s in starts if 0 < s < len(S)] + [len(S)]))
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            rows = S[b0:b1]
            if len(rows) < 2:
                continue
            imgs = m[rows]
            inB = np.zeros(n1, np.bool_); inB[rows] = True
            colidx = -np.ones(n2, np.int64); colidx[imgs] = np.arange(len(rows))
            V = _block_votes(ip1, ix1, ip2, ix2, m, inB, rows, colidx)
            V += 1e-3 * _block_ties(st["c1"], st["c2"], st["p1"], st["p2"], st["tp"], rows, imgs)
            if st["dc"]:
                V[st["d2"][imgs][None, :] > st["d1"][rows][:, None]] -= 1e6
            r_, c_ = linear_sum_assignment(V, maximize=True)
            m2 = m.copy(); m2[rows[r_]] = imgs[c_]
            e2 = _edge_corr(ip1, ix1, ip2, ix2, m2)
            if e2 > ec + 1e-12:
                m, ec = m2, e2; improved = True
        if not improved and rd % 2 == 1:
            break
    return m, ec


def _perc_weights(d1, d2, on):
    """Evidence weight of a mark spread through pair (a, b): 1/sqrt(log2(1+d_a) log2(1+d_b)),
    normalised so a median-degree pair weighs 1 (Adamic-Adar-like: hub pairs count less)."""
    if not on:
        return dict(w1=np.ones(len(d1)), w2=np.ones(len(d2)), ts=1.0)
    f = lambda d: 1.0 / np.sqrt(np.log2(2.0 + d))
    w1, w2 = f(d1.astype(float)), f(d2.astype(float))
    return dict(w1=w1 / np.median(w1), w2=w2 / np.median(w2), ts=0.1)


def align_csr(A1, A2, seed=0, verbose=False, **kw):
    cfg = {**DEFAULTS, **kw}
    T = {}; t0 = time.time()
    A1, ip1, ix1 = csr_parts(A1); A2, ip2, ix2 = csr_parts(A2)
    n1, n2, L = A1.shape[0], A2.shape[0], cfg["L"]
    D = cfg["D"] if cfg["D"] != "auto" else (4096 if n1 <= 5000 else 1024)
    assert n1 <= n2, "pass the smaller graph first (or use align_graphs)"
    f1, f2 = node_features(A1, ip1, ix1, cfg), node_features(A2, ip2, ix2, cfg)
    names = cfg["feats"] or [k for k in f1 if k in f2]
    lev1 = np.stack([levels(f1[k], L) for k in names], 1)
    lev2 = np.stack([levels(f2[k], L) for k in names], 1)
    H1, H2 = level_hists(A1, lev1, L, cfg["K"]), level_hists(A2, lev2, L, cfg["K"])
    del f1, f2
    T["features"] = time.time() - t0; t = time.time()
    rng0 = np.random.default_rng(seed)
    if cfg["gw"]:
        dbar = A1.sum() / n1
        if cfg["qw_norm"] == "sym":
            rho = None
        else:
            rho = 1.02 * max(spectral_radius(A1 / np.sqrt(dbar)), spectral_radius(A2 / np.sqrt(dbar)))
        p1, _ = qw_embed(A1, dbar, cfg["geta"], rho=rho, norm=cfg["qw_norm"])
        p2, _ = qw_embed(A2, dbar, cfg["geta"], rho=rho, norm=cfg["qw_norm"])
        p1, p2 = compress(p1, p2, cfg["qw_dim"])
        p1, p2 = np.ascontiguousarray(p1), np.ascontiguousarray(p2)
        a, b = rng0.integers(0, n1, 20000), rng0.integers(0, n2, 20000)
        g = np.einsum("ij,ij->i", p1[a], p2[b])
        mu_g, sd_g = float(g.mean()), float(g.std() + 1e-12)
    else:
        p1 = np.zeros((n1, 1), np.float32); p2 = np.zeros((n2, 1), np.float32); mu_g, sd_g = 0.0, 1.0
    T["qwalk"] = time.time() - t
    U = sp.triu(A1, 1).tocoo()
    st = dict(ip1=ip1, ix1=ix1, ip2=ip2, ix2=ix2, n1=n1, n2=n2, D=D, p1=p1, p2=p2,
              dc=(cfg["noise"] == "removal"), d1=np.diff(ip1), d2=np.diff(ip2),
              **_perc_weights(np.diff(ip1), np.diff(ip2), cfg["perc_weight"] is True),
              U1=np.stack([U.row, U.col], 1).astype(np.int64))
    Ig = None
    if cfg["gw"] and cfg["gknn"]:
        t = time.time()
        if n2 > cfg["hnsw_n"]:
            index = faiss.IndexHNSWFlat(p2.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = max(64, 4 * cfg["gknn"])
        else:
            index = faiss.IndexFlatIP(p2.shape[1])
        index.add(p2)
        _, Ig = index.search(p1, cfg["gknn"])
        T["knn"] = T.get("knn", 0) + time.time() - t
    best = None
    n_restarts = cfg["restarts"] if cfg["restarts"] != "auto" else (3 if n1 <= 5000 else 1)
    if cfg["perc_weight"] == "both":
        n_restarts = max(n_restarts, 2)
        W = [_perc_weights(st["d1"], st["d2"], False), _perc_weights(st["d1"], st["d2"], True)]
    for rs in range(n_restarts):
        if cfg["perc_weight"] == "both":                   # alternate plain / evidence-weighted marks
            st.update(W[rs % 2]); r_eff = 2 if rs % 2 == 0 else 1.5
        else:
            r_eff = cfg["perc_r"]
        t = time.time()
        B = make_basis(np.random.default_rng(seed * 1000 + rs), len(names), L, D)
        b1, b2 = hd_codes(H1, B), hd_codes(H2, B)
        c1, c2 = b1.view(np.uint64), b2.view(np.uint64)
        a, b = rng0.integers(0, n1, 20000), rng0.integers(0, n2, 20000)
        hd = 1.0 - 2.0 * np.unpackbits(b1[a] ^ b2[b], axis=1).sum(1) / D
        tp = np.array([D, hd.mean(), hd.std() + 1e-12, mu_g, sd_g, cfg["gw"]], np.float64)
        st.update(c1=c1, c2=c2, tp=tp)
        T["codes"] = T.get("codes", 0) + time.time() - t; t = time.time()
        _, I12 = knn_hamming(b2, b1, max(cfg["knn"], 2), D, cfg["hnsw_n"])
        I_all = I12 if Ig is None else np.concatenate([I12, Ig], 1)
        st["I12"] = I_all
        T["knn"] = T.get("knn", 0) + time.time() - t; t = time.time()
        s1, s2 = _seeds(st, I_all, cfg["seed_frac"], cfg["seed_mode"])
        diag_rs = dict(seeds=(s1.copy(), s2.copy()), I_all=I_all, passes=[])
        T["seeds"] = T.get("seeds", 0) + time.time() - t; t = time.time()
        ec_best_rs = -1; m_rs = None
        for ps in range(cfg["passes"]):
            mp, nmarks = percolate(ip1, ix1, ip2, ix2, s1, s2, c1, c2, p1, p2, tp,
                                    r_eff, cfg["max_expand"], (cfg["spread_cap"] if cfg["spread_cap"] != "auto" else (1e6 if n1 <= 5000 else 3e4)),
                                    float(cfg["ews_budget"] * ip1[-1]), bool((cfg["fix_patch"] if cfg["fix_patch"] != "auto" else n1 > 5000) and ps > 0), st["dc"], st["w1"], st["w2"], st["ts"])
            T["percolate"] = T.get("percolate", 0) + time.time() - t; t = time.time()
            m = _complete(st, mp, I_all, cfg, seed)
            m, ec = (_polish_lap if cfg["lap"] else _polish)(st, m, cfg)
            T["polish"] = T.get("polish", 0) + time.time() - t; t = time.time()
            if cfg["ls"]:
                m = _local_search(ip1, ix1, ip2, ix2, m.copy(), cfg["ls"], cfg["ls_cands"], cfg["vote_dcap"], st["dc"])
                ec = _edge_corr(ip1, ix1, ip2, ix2, m)
            T["ls"] = T.get("ls", 0) + time.time() - t; t = time.time()
            if cfg["repair"]:
                m, ec = _repair(st, m, cfg, seed * 7919 + rs * 31 + ps)
                T["repair"] = T.get("repair", 0) + time.time() - t; t = time.time()
            diag_rs["passes"].append(dict(perc=mp.copy(), m=m.copy(), ec=ec))
            if verbose:
                print(f"  restart {rs} pass {ps}: percolated {np.sum(mp >= 0)}/{n1}, marks {nmarks}, EC {ec:.4f}", flush=True)
            if ec <= ec_best_rs:
                break
            ec_best_rs, m_rs = ec, m
            s1, s2 = _giant_patch(st, m)
        if best is None or ec_best_rs > best[1]:
            best = (m_rs, ec_best_rs, rs, diag_rs)
    T["total"] = time.time() - t0
    info = dict(ec=best[1], restart=best[2], times={k: round(v, 2) for k, v in T.items()})
    if cfg.get("diag"):
        info["diag"] = best[3]
    return best[0], info

# ---- quantum-walk GRAMPA ----

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply, eigsh


def spectral_radius(A):
    try:
        return float(abs(eigsh(A.astype(np.float64), k=1, which="LA", return_eigenvectors=False, tol=1e-3)[0]))
    except Exception:
        return float(np.sqrt(A.sum(1).max()))


def cheb_walk(As, v, rho, dt, S, tol=1e-10):
    """psi(s*dt) = exp(-i As s dt) v for s=0..S by Chebyshev propagation (As symmetric,
    spectrum in [-rho, rho]); c_k = (2 - delta_k0) (-i)^k J_k(rho dt)."""
    from scipy.special import jv
    tau = rho * dt
    K = int(tau + 10)
    while abs(jv(K, tau)) > tol:
        K += 2
    c = jv(np.arange(K + 1), tau) * ((-1j) ** np.arange(K + 1)); c[1:] *= 2
    out = np.empty((S + 1, v.shape[0]), np.complex128)
    out[0] = v
    psi = v.astype(np.complex128)
    Ar = (As / rho).tocsr()
    for s in range(1, S + 1):
        T0 = psi; T1 = Ar @ psi
        acc = c[0] * T0 + c[1] * T1
        for k in range(2, K + 1):
            T2 = 2 * (Ar @ T1) - T0
            acc += c[k] * T2
            T0, T1 = T1, T2
        psi = acc
        out[s] = psi
    return out


def qw_embed(A, dbar, eta=0.5, T_mult=6.0, nyq=1.8, rho=None, method="expm", norm="mean"):
    if norm == "sym":                          # D^-1/2 A D^-1/2: spectral radius 1
        d = np.asarray(A.sum(1)).ravel(); s = 1 / np.sqrt(np.maximum(d, 1))
        As = sp.diags(s) @ A.astype(np.float64) @ sp.diags(s); As = As.tocsr(); rho = 1.0
    else:
        As = (A.astype(np.float64) / np.sqrt(dbar)).tocsr()
    rho = rho or spectral_radius(As) * 1.02
    dt = nyq * np.pi / (2 * rho)   # nyq<=1: no aliasing for |l_a-m_b|<=2rho; nyq=1.8 aliases only |x|>~rho, weight<=1/rho^2
    T = T_mult / eta
    S = int(np.ceil(T / dt))
    n = A.shape[0]
    if method == "cheb":
        psi = cheb_walk(As, np.ones(n, np.complex128), rho, dt, S)
    else:
        psi = expm_multiply(-1j * As, np.ones(n, np.complex128), start=0, stop=S * dt, num=S + 1, endpoint=True)
    w = np.exp(-eta * dt * np.arange(S + 1)) * dt / eta
    w[0] *= 0.5
    sw = np.sqrt(w)[:, None]
    phi = np.empty((n, 2 * (S + 1)), np.float32)
    phi[:, :S + 1] = (psi.real * sw).T; phi[:, S + 1:] = (psi.imag * sw).T
    del psi
    return phi, dict(rho=rho, dt=dt, S=S)


def compress(p1, p2, r=64, energy=0.9999):
    """Project both embeddings onto the top right-singular vectors of [p1; p2]:
    preserves p1 p2^T up to the discarded energy. Returns float32 (n x r')."""
    if p1.shape[1] <= r:
        return p1, p2
    G = (p1.T @ p1).astype(np.float64) + (p2.T @ p2).astype(np.float64)   # no n x d float64 copy
    w, V = np.linalg.eigh(G)
    w, V = w[::-1], V[:, ::-1]
    keep = min(r, int(np.searchsorted(np.cumsum(w) / w.sum(), energy) + 1))
    V = V[:, :keep]
    return (p1 @ V).astype(np.float32), (p2 @ V).astype(np.float32)

# ---- array-based percolation ----

import numpy as np
from numba import njit



@njit(cache=True, inline="always")
def _slot(keys, mask, key):
    h = ((key * np.int64(-7046029254386353131)) >> np.int64(20)) & mask
    while True:
        k = keys[h]
        if k == key or k == EMPTY:
            return h
        h = (h + 1) & mask


@njit(cache=True)
def _rehash(keys, vals, newcap):
    nk = np.full(newcap, EMPTY, np.int64); nv = np.zeros(newcap, vals.dtype); mask = newcap - 1
    for s in range(keys.shape[0]):
        k = keys[s]
        if k != EMPTY:
            h = _slot(nk, mask, k); nk[h] = k; nv[h] = vals[s]
    return nk, nv


@njit(cache=True)
def _grow(a, newcap):
    b = np.empty(newcap, a.dtype); b[:a.shape[0]] = a
    return b


@njit(cache=True, inline="always")
def _hpush(hp, hi, hj, hs, pr, i, j):
    c = hs
    while c > 0:
        par = (c - 1) >> 1
        if hp[par] <= pr:
            break
        hp[c] = hp[par]; hi[c] = hi[par]; hj[c] = hj[par]
        c = par
    hp[c] = pr; hi[c] = i; hj[c] = j


@njit(cache=True, inline="always")
def _hpop(hp, hi, hj, hs):
    """Remove root of heap of size hs (caller decrements). Returns root."""
    rp, ri, rj = hp[0], hi[0], hj[0]
    n = hs - 1
    lp, li, lj = hp[n], hi[n], hj[n]
    c = 0
    while True:
        l = 2 * c + 1
        if l >= n:
            break
        s = l
        if l + 1 < n and hp[l + 1] < hp[l]:
            s = l + 1
        if lp <= hp[s]:
            break
        hp[c] = hp[s]; hi[c] = hi[s]; hj[c] = hj[s]
        c = s
    hp[c] = lp; hi[c] = li; hj[c] = lj
    return rp, ri, rj


@njit(cache=True)
def _compact(mk, mv, m1, m2, n2, r, c1, c2, p1, p2, tp, nlive, ts):
    """Rebuild the heap from live candidate pairs only (drops stale entries)."""
    cap = max(2 * nlive, 1024)
    hp = np.empty(cap); hi = np.empty(cap, np.int64); hj = np.empty(cap, np.int64); hs = 0
    for s in range(mk.shape[0]):
        k = mk[s]
        if k == EMPTY or mv[s] < r:
            continue
        i = k // n2; j = k - i * n2
        if m1[i] >= 0 or m2[j] >= 0:
            continue
        if hs == hp.shape[0]:
            hp = _grow(hp, 2 * hs); hi = _grow(hi, 2 * hs); hj = _grow(hj, 2 * hs)
        hp[hs] = -(mv[s] + ts * _tie(c1, c2, p1, p2, tp, i, j)); hi[hs] = i; hj[hs] = j; hs += 1
    for c0 in range((hs >> 1) - 1, -1, -1):           # bottom-up heapify
        c = c0
        while True:
            l = 2 * c + 1
            if l >= hs:
                break
            m = l
            if l + 1 < hs and hp[l + 1] < hp[l]:
                m = l + 1
            if hp[c] <= hp[m]:
                break
            hp[c], hp[m] = hp[m], hp[c]; hi[c], hi[m] = hi[m], hi[c]; hj[c], hj[m] = hj[m], hj[c]
            c = m
    return hp, hi, hj, hs


@njit(cache=True)
def _spread(a, b, ip1, ix1, ip2, ix2, m1, m2, c1, c2, p1, p2, tp, r, cap, n2, dc, w1, w2, ts,
            mk, mv, mc, uk, uc, hp, hi, hj, hs, nr):
    # used-set
    if 2 * (uc + 1) > uk.shape[0]:
        uk, _ = _rehash(uk, np.zeros(uk.shape[0], np.int8), 2 * uk.shape[0])
    key = a * n2 + b
    h = _slot(uk, uk.shape[0] - 1, key)
    if uk[h] == key:
        return mk, mv, mc, uk, uc, hp, hi, hj, hs, nr
    uk[h] = key; uc += 1
    da = ip1[a + 1] - ip1[a]; db = ip2[b + 1] - ip2[b]
    if da * db > cap:
        return mk, mv, mc, uk, uc, hp, hi, hj, hs, nr
    for p in range(ip1[a], ip1[a + 1]):
        i = ix1[p]
        if m1[i] >= 0:
            continue
        for q in range(ip2[b], ip2[b + 1]):
            j = ix2[q]
            if m2[j] >= 0:
                continue
            if dc and (ip2[j + 1] - ip2[j]) > (ip1[i + 1] - ip1[i]):
                continue
            if 2 * (mc + 1) > mk.shape[0]:
                mk, mv = _rehash(mk, mv, 2 * mk.shape[0])
            k = i * n2 + j
            s = _slot(mk, mk.shape[0] - 1, k)
            if mk[s] != k:
                mk[s] = k; mv[s] = 0; mc += 1
            old_v = mv[s]
            mv[s] += w1[a] * w2[b]
            v = mv[s]
            if old_v < r and v >= r:
                nr += 1
            if v >= r:
                if hs >= 2 * nr + 4096:
                    hp, hi, hj, hs = _compact(mk, mv, m1, m2, n2, r, c1, c2, p1, p2, tp, nr, ts)
                    nr = max(hs, 1)
                if hs == hp.shape[0]:
                    hp = _grow(hp, 2 * hs); hi = _grow(hi, 2 * hs); hj = _grow(hj, 2 * hs)
                _hpush(hp, hi, hj, hs, -(v + ts * _tie(c1, c2, p1, p2, tp, i, j)), i, j)
                hs += 1
    return mk, mv, mc, uk, uc, hp, hi, hj, hs, nr


@njit(cache=True)
def percolate(ip1, ix1, ip2, ix2, s1, s2, c1, c2, p1, p2, tp, r, max_expand, cap, budget, fix, dc, w1, w2, ts):
    n1 = ip1.shape[0] - 1; n2 = ip2.shape[0] - 1
    m1 = -np.ones(n1, np.int64); m2 = -np.ones(n2, np.int64)
    if fix:
        for t in range(s1.shape[0]):
            m1[s1[t]] = s2[t]; m2[s2[t]] = s1[t]
    cap0 = 1 << 16
    mk = np.full(cap0, EMPTY, np.int64); mv = np.zeros(cap0, np.float32); mc = 0
    uk = np.full(cap0, EMPTY, np.int64); uc = 0
    hp = np.empty(cap0); hi = np.empty(cap0, np.int64); hj = np.empty(cap0, np.int64); hs = 0; nr = 0
    for t in range(s1.shape[0]):
        mk, mv, mc, uk, uc, hp, hi, hj, hs, nr = _spread(s1[t], s2[t], ip1, ix1, ip2, ix2, m1, m2, c1, c2, p1, p2, tp, r, cap, n2, dc, w1, w2, ts,
                                                     mk, mv, mc, uk, uc, hp, hi, hj, hs, nr)
    expand = 0
    while True:
        while hs > 0:
            negs, i, j = _hpop(hp, hi, hj, hs); hs -= 1
            if m1[i] >= 0 or m2[j] >= 0:
                continue
            v = mv[_slot(mk, mk.shape[0] - 1, i * n2 + j)]
            if abs(-negs - (v + ts * _tie(c1, c2, p1, p2, tp, i, j))) > 1e-6:
                continue
            m1[i] = j; m2[j] = i
            mk, mv, mc, uk, uc, hp, hi, hj, hs, nr = _spread(i, j, ip1, ix1, ip2, ix2, m1, m2, c1, c2, p1, p2, tp, r, cap, n2, dc, w1, w2, ts,
                                                         mk, mv, mc, uk, uc, hp, hi, hj, hs, nr)
        if expand >= max_expand:
            break
        expand += 1
        # best-first, work-budgeted ExpandWhenStuck
        nc = 0
        ca = np.empty(1024, np.int64); cb = np.empty(1024, np.int64); cs = np.empty(1024)
        for i in range(n1):
            if m1[i] < 0:
                continue
            j = m1[i]
            for p in range(ip1[i], ip1[i + 1]):
                a = ix1[p]
                if m1[a] >= 0:
                    continue
                for q in range(ip2[j], ip2[j + 1]):
                    b = ix2[q]
                    if m2[b] >= 0:
                        continue
                    if dc and (ip2[b + 1] - ip2[b]) > (ip1[a + 1] - ip1[a]):
                        continue
                    if uk[_slot(uk, uk.shape[0] - 1, a * n2 + b)] == a * n2 + b:
                        continue
                    if nc == ca.shape[0]:
                        ca = _grow(ca, 2 * nc); cb = _grow(cb, 2 * nc); cs = _grow(cs, 2 * nc)
                    s = _slot(mk, mk.shape[0] - 1, a * n2 + b)
                    v = mv[s] if mk[s] == a * n2 + b else 0
                    ca[nc] = a; cb[nc] = b; cs[nc] = v + ts * _tie(c1, c2, p1, p2, tp, a, b); nc += 1
        if nc == 0:
            break
        order = np.argsort(-cs[:nc])
        work = 0.0; new = 0
        for t in order:
            a = ca[t]; b = cb[t]
            if m1[a] >= 0 or m2[b] >= 0:
                continue
            ucb = uc
            mk, mv, mc, uk, uc, hp, hi, hj, hs, nr = _spread(a, b, ip1, ix1, ip2, ix2, m1, m2, c1, c2, p1, p2, tp, r, cap, n2, dc, w1, w2, ts,
                                                         mk, mv, mc, uk, uc, hp, hi, hj, hs, nr)
            if uc > ucb:
                new += 1
                work += (ip1[a + 1] - ip1[a]) * (ip2[b + 1] - ip2[b])
            if work > budget:
                break
        if new == 0:
            break
    return m1, mc

# ============================== convenience API / CLI ==============================
def align_graphs(G1, G2, seed=0, **overrides):
    """Align two undirected networkx graphs with arbitrary node labels.
    Returns ({G1 node: G2 node}, info). If G1 is larger, it is aligned the other way
    round and inverted, so G1's extra nodes are left unmapped."""
    import networkx as nx
    if G1.number_of_nodes() > G2.number_of_nodes():
        inv, info = align_graphs(G2, G1, seed, **overrides)
        return {v: u for u, v in inv.items()}, info
    n1, n2 = list(G1.nodes()), list(G2.nodes())
    A1 = nx.to_scipy_sparse_array(G1, nodelist=n1, format="csr", dtype=np.float32)
    A2 = nx.to_scipy_sparse_array(G2, nodelist=n2, format="csr", dtype=np.float32)
    A1.setdiag(0); A2.setdiag(0); A1.eliminate_zeros(); A2.eliminate_zeros()
    A1 = ((A1 + A1.T) > 0).astype(np.float32).tocsr(); A2 = ((A2 + A2.T) > 0).astype(np.float32).tocsr()
    m, info = align_csr(A1, A2, seed=seed, **overrides)
    return {n1[i]: n2[int(j)] for i, j in enumerate(m)}, info


if __name__ == "__main__":
    import sys
    import networkx as nx
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__); sys.exit(0)
    G1 = nx.read_edgelist(args[0]); G2 = nx.read_edgelist(args[1])
    mapping, info = align_graphs(G1, G2)
    out = open(args[2], "w") if len(args) > 2 else sys.stdout
    for u, v in mapping.items():
        print(f"{u}\t{v}", file=out)
    print(f"edge correctness: {info['ec']:.4f}  times: {info['times']}", file=sys.stderr)