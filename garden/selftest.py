"""Self-tests (no API call).  Usage: python selftest.py [cora]   -> prints ALL PASS
  1. Example 1 of the paper (nine-node graph, no data needed): v4 is the only structurally trapped node, it is a
     residual error, and moving it to C3 fixes it (the definition used by Table IV, paper_tables.trapping).
  2. Exact merge score (EQ5 alternative): merge_delta_exact equals the objective change computed from scratch with
     the exact centroid of the merged community, for random pairs over a sequence of merges (needs Cora).
  3. Document selection: every mode returns at most r = 10 distinct member documents without near-duplicates
     (cosine >= theta = 0.8), and the graph-aware mode is deterministic (needs Cora)."""
import sys
import time

import numpy as np

import llm
from core import GraphState, RDM, local_move
from paper_tables import trapping


def test_example1():
    t1, t2, t3 = (1.0, 0.0), (0.0, 1.0), (0.6, 0.8)
    E = np.array([t1, t1, t1, t3, t2, t2, t2, t3, t3])           # v1..v9 -> index 0..8
    y = np.array([0, 0, 0, 2, 1, 1, 1, 2, 2])
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (4, 5), (5, 6), (6, 4), (5, 7), (7, 8)]
    nbrs = [[] for _ in range(9)]
    for u, w in edges:
        nbrs[u].append(w); nbrs[w].append(u)
    nbrs = [np.array(a) for a in nbrs]
    before = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])                # v4 in C1
    after = np.array([0, 0, 0, 2, 1, 1, 1, 2, 2])                 # v4 moved to C3
    r = trapping(y, E, nbrs, before, after)
    ok = (abs(r["trapped"] - 1 / 9) < 1e-12 and abs(r["errors"] - 1 / 9) < 1e-12
          and r["trapped_of_err"] == 1.0 and r["fixed"] == 1.0)
    print(f"  [1] Example 1: trapped {r['trapped']:.3f}, errors {r['errors']:.3f}, trapped/errors {r['trapped_of_err']:.1f}, "
          f"fixed {r['fixed']:.1f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def brute_delta(obj, A, B, e):
    """Objective change of merging B into A with the exact centroid of A u B, computed from scratch in float64."""
    gs = obj.gs

    def sem_of(S, comm):
        own = S[np.arange(gs.n), comm]
        S2 = S.copy(); S2[np.arange(gs.n), comm] = -np.inf
        return float((own - S2.max(1)).mean())

    S0 = obj.Sim.astype(np.float64)
    before = (1 - obj.lam) * gs.modularity() + obj.lam * obj.scale * sem_of(S0, gs.comm)
    members = np.flatnonzero((gs.comm == A) | (gs.comm == B))
    mu = obj.E[members].astype(np.float64).sum(0)
    mu /= np.linalg.norm(mu)
    S = S0.copy()
    S[:, A] = ((1 + obj.E.astype(np.float64) @ mu) / 2).astype(obj.Sim.dtype)
    S[:, B] = -np.inf
    comm = gs.comm.copy(); comm[comm == B] = A
    after = (1 - obj.lam) * (gs.modularity() + gs.dq_merge(A, B, e)) + obj.lam * obj.scale * sem_of(S, comm)
    return after - before


def test_exact_merge(ds, E, nbrs, deg, K, init, n_pairs=40, n_steps=25):
    from methods import _centroids
    comm, K0 = init
    gs = GraphState(nbrs, deg, comm.copy(), K0)
    obj = RDM(gs, E, _centroids(E, gs.comm, gs.K), 0.5, normalize=True)
    local_move(obj, gs, K)
    obj.prepare_exact_merge()
    rng = np.random.default_rng(0)
    worst, step = 0.0, 0
    for step in range(n_steps):
        pairs = list(gs.inter_edges().items())
        a, b = sorted(gs.alive(), key=lambda c: (gs.dC[c], gs.size[c]))[:2]
        if (min(a, b), max(a, b)) not in dict(pairs):
            pairs.append(((min(a, b), max(a, b)), 0))
        for i in rng.choice(len(pairs), size=min(n_pairs, len(pairs)), replace=False):
            (A, B), e = pairs[i]
            d1, d2 = obj.merge_delta_exact(A, B, e), brute_delta(obj, A, B, e)
            worst = max(worst, abs(d1 - d2) / max(abs(d2), 1e-9))
        (A, B), e = max(pairs, key=lambda p: obj.merge_delta_exact(p[0][0], p[0][1], p[1]))
        obj.apply_merge_exact(A, B, e)
        if gs.n_comm() <= K:
            break
    ok = worst < 1e-6
    print(f"  [2] exact merge score vs brute force: max relative error {worst:.1e} over {step + 1} merges -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_evidence(ds, E, nbrs, init):
    comm, K0 = init
    big = [c for c in range(K0) if (comm == c).sum() >= 5]
    ok = True
    for mode in ("graph", "centroid", "random"):
        llm.EVIDENCE, llm.EVIDENCE_SEED = mode, 0
        for c in big:
            mem = np.flatnonzero(comm == c)
            ids = [v for v, _ in llm.representative_docs(mem, nbrs, comm, E, ds["texts"])]
            ok &= set(ids) <= set(mem.tolist()) and len(ids) == len(set(ids)) and 0 < len(ids) <= 10
            if len(ids) > 1:
                G = E[ids] @ E[ids].T; np.fill_diagonal(G, 0)
                ok &= bool(G.max() < 0.8 + 1e-6)
            if mode == "graph":
                again = [v for v, _ in llm.representative_docs(mem, nbrs, comm, E, ds["texts"])]
                ok &= again == ids
    llm.EVIDENCE = "graph"
    print(f"  [3] document selection (graph / centroid / random) on {len(big)} communities -> {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    t0 = time.time()
    res = [test_example1()]
    name = sys.argv[1] if len(sys.argv) > 1 else "cora"
    from data import load, node_embeddings, adjacency
    from methods import louvain_init
    ds = load(name); E = node_embeddings(ds); nbrs, deg = adjacency(ds); K = len(ds["label_names"])
    init = louvain_init(ds, K, seed=0)
    res.append(test_exact_merge(ds, E, nbrs, deg, K, init))
    res.append(test_evidence(ds, E, nbrs, init))
    print(f"{'ALL PASS' if all(res) else 'SOME TESTS FAILED'}  ({time.time() - t0:.0f}s)")
    sys.exit(0 if all(res) else 1)
