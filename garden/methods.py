"""Methods of Section IV. Every method starts from the same initial partition C(0) for a given seed and
returns exactly K non-empty communities.
  Louvain        merge C(0) to K with graph modularity, then graph-only refinement
  SN-modularity  graph modularity weighted by within-community embedding compactness
  SemLocal       objective (1) with centroid prototypes, adjacent-community moves only      (proto="centroid")
  SemLocal-Desc  objective (1) with description prototypes (centroids below n_min nodes)    (proto="llm")
  GARDEN         SemLocal + one non-local candidate when centroid and description agree     (proto="cagree")
  Centroid-NL    ... candidate from the centroid view alone                                  (proto="cexp")
  Description-NL ... candidate from the description view alone                               (proto="dexp")
"""
import networkx as nx
import numpy as np

from core import GraphState, Modularity, SNModularity, RDM, RDMAgree, local_move, merge_to_k, new_move_stats


def louvain_init(ds, K, seed=0, resolution=1.0):
    """C(0): the last level of the Louvain hierarchy that still has at least K communities
    (Section III; Algorithm 1, lines 1-2). The number of communities decreases strictly from level to level."""
    G = nx.Graph()
    G.add_nodes_from(range(ds["n"]))
    G.add_edges_from(map(tuple, ds["edges"]))
    comms = None
    for part in nx.community.louvain_partitions(G, seed=seed, resolution=resolution):
        if len(part) < K:
            break
        comms = part
    if comms is None:
        raise ValueError(f"every Louvain level has fewer than K={K} communities")
    comm = np.zeros(ds["n"], dtype=np.int64)
    for i, c in enumerate(comms):
        comm[list(c)] = i
    return comm, len(comms)


def _centroids(E, comm, K):
    P = np.zeros((K, E.shape[1]), dtype=np.float32)
    np.add.at(P, comm, E)
    return P


def run_louvain_k(ds, nbrs, deg, K, init, verbose=False):
    comm, K0 = init
    gs = GraphState(nbrs, deg, comm, K0)
    obj = Modularity(gs)
    merge_to_k(obj, gs, K, verbose)
    local_move(obj, gs, K, verbose=verbose)
    return gs.relabel(), {"K0": K0}


def run_sn_centroid(ds, nbrs, deg, E, K, init, sigma_scale=1.0, verbose=False):
    comm, K0 = init
    e = ds["edges"]
    sigma = float(np.linalg.norm(E[e[:, 0]] - E[e[:, 1]], axis=1).mean()) * sigma_scale
    gs = GraphState(nbrs, deg, comm, K0)
    obj = SNModularity(gs, E, sigma)
    local_move(obj, gs, K, verbose=verbose)
    merge_to_k(obj, gs, K, verbose)
    local_move(obj, gs, K, verbose=verbose)
    return gs.relabel(), {"K0": K0, "sigma": sigma, "obj": obj.value()}


def run_rdm(ds, nbrs, deg, E, K, init, lam, proto="centroid", describer=None, max_iter=6, min_llm_size=5,
            reliability=False, normalize=True, labels=None, verbose=False):
    """Algorithm 1 (proto="cagree") and its controlled variants. Prototypes are fixed during each local-move /
    merge phase and recomputed between phases; descriptions are reused while the node overlap stays >= tau.
    normalize: calibrate c by (3) on C(0) (paper setting). reliability: optional retrieval-vs-permutation gate
    that sets lambda to 0 when the semantic signal is at chance level (not part of the paper; off by default).
    labels: ground-truth classes, used only to count move statistics (Fig. 3 and Table V), never in a decision."""
    comm, K0 = init
    gs = GraphState(nbrs, deg, comm, K0)
    obj = None
    info = {"K0": K0, "iters": 0, "llm_calls": 0}
    stats = new_move_stats(labels)
    prev = None
    stopped_early = False
    for it in range(max_iter):
        alive = gs.alive()
        if proto == "centroid":
            P = _centroids(E, gs.comm, gs.K)
        elif proto in ("cagree", "cexp", "dexp"):     # centroid prototypes + candidate expansion
            P = _centroids(E, gs.comm, gs.K)
            big = alive[gs.size[alive] >= min_llm_size]
            describer.update(gs.comm, big)
            Zadv = describer.prototypes(gs.K)
        elif proto == "llm":                          # description prototypes; centroids below n_min nodes
            big = alive[gs.size[alive] >= min_llm_size]
            describer.update(gs.comm, big)
            P = describer.prototypes(gs.K)
            small = alive[gs.size[alive] < min_llm_size]
            if len(small):
                C = _centroids(E, gs.comm, gs.K)
                P[small] = C[small]
        else:
            raise ValueError(proto)
        if obj is None:
            obj = (RDMAgree if proto in ("cagree", "cexp", "dexp") else RDM)(gs, E, P, lam, normalize=normalize)
            info["sem_scale"] = obj.scale
            if proto in ("cagree", "cexp", "dexp"):
                obj.mode = {"cagree": "agree", "cexp": "cent", "dexp": "desc"}[proto]
        else:
            obj.set_prototypes(P)
        if proto in ("cagree", "cexp", "dexp"):
            obj.set_advisor(Zadv)
        if reliability:
            excl = describer.fit_mask(gs.n) if describer is not None else None
            reliable, acc, chance = obj.reliability_test(exclude=excl)
            obj.lam = lam if reliable else 0.0
            info.setdefault("reliability", []).append(dict(acc=round(acc, 4), chance=round(chance, 4), lam_eff=obj.lam))
        if verbose:
            print(f"  iter {it}: K={gs.n_comm()} Q={gs.modularity():.4f} Qsem={obj.sem_value():.4f} obj={obj.value():.4f}")
        if it == 0:
            small0 = set(alive[gs.size[alive] < min_llm_size].tolist())
        local_move(obj, gs, K, verbose=verbose, stats=stats)
        if it == 0:
            fi = dict(small_init=len(small0), emptied_by_moves=len(small0 - set(gs.alive().tolist())))
        if gs.n_comm() > K:
            merge_to_k(obj, gs, K, verbose)
        if it == 0:
            a = gs.alive()
            fi.update(small_after_merge=int((gs.size[a] < min_llm_size).sum()), min_size_after=int(gs.size[a].min()))
            info["first_iter"] = fi
        info["iters"] = it + 1
        cur = gs.comm.copy()
        if prev is not None and np.array_equal(cur, prev):
            stopped_early = True                      # Algorithm 1, line 14
            break
        prev = cur
    # Algorithm 1, lines 16-18: after the last iteration (t = T), describe the returned partition under the same
    # tau rule. After an early stop (line 14) the returned partition is the one described at the start of that
    # iteration, so no update is needed.
    if describer is not None and not stopped_early:
        alive = gs.alive()
        describer.update(gs.comm, alive[gs.size[alive] >= min_llm_size])
    info["Qsem"] = obj.sem_value()
    info["moves"] = {k: v for k, v in stats.items() if k != "y"}
    pred = gs.relabel()
    if describer is not None:
        info["llm_calls"] = describer.calls
        info["llm_batches"] = describer.batches
        txt = describer.texts()
        info["descriptions"] = {int(pred[np.flatnonzero(gs.comm == c)[0]]): txt[c] for c in gs.alive() if c in txt}
    return pred, info
