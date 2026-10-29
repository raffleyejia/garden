"""Clustering runs. Appends one JSON row per (method, lambda) to results/{dataset}.jsonl (or --out) and saves
the partition to results/preds/{dataset}_{method}_{lambda}_{seed}_{tag}.npy.

Usage: python run.py --dataset cora --methods louvain,sn,semlocal,semlocal-desc,garden,centroid-nl,desc-nl --seed 0
Methods (paper name):  louvain (Louvain), sn (SN-modularity), semlocal (SemLocal), semlocal-desc (SemLocal-Desc),
                       garden (GARDEN), centroid-nl (Centroid-NL), desc-nl (Description-NL)
Defaults follow the paper: lambda = 0.5, T = 6, tau = 0.9, c calibrated by (3), graph-aware document selection,
fixed-prototype merge score."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import core
import llm
from core import GraphState, RDM
from data import load, node_embeddings, adjacency
from evaluate import evaluate
from llm import Describer
from methods import louvain_init, run_louvain_k, run_sn_centroid, run_rdm, _centroids

DOMAIN = {
    "cora": "citation network of machine-learning papers (title + abstract)",
    "citeseer": "citation network of computer-science papers",
    "wikics": "hyperlink network of Wikipedia articles on computer-science topics",
    "arxiv": "citation network of arXiv computer-science papers (title + abstract)",
}
PROTO = {"semlocal": "centroid", "semlocal-desc": "llm", "garden": "cagree", "centroid-nl": "cexp", "desc-nl": "dexp"}
METHODS = ["louvain", "sn"] + list(PROTO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DOMAIN))
    ap.add_argument("--methods", default="garden", help="comma-separated, from: " + ", ".join(METHODS))
    ap.add_argument("--lam", type=float, nargs="+", default=[0.5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--K", type=int, default=None, help="number of communities (default: number of classes)")
    ap.add_argument("--max-iter", type=int, default=6, help="T")
    ap.add_argument("--lazy", type=float, default=0.9, help="tau: a description is regenerated when the node overlap drops below it")
    ap.add_argument("--llm-model", default="claude-haiku-4-5")
    ap.add_argument("--evidence", default="graph", choices=["graph", "centroid", "random"],
                    help="EQ5: documents offered to the language model (graph = paper)")
    ap.add_argument("--merge-score", default="frozen", choices=["frozen", "exact"],
                    help="EQ5: prototype of a candidate merged community (frozen = paper's fixed-prototype surrogate)")
    ap.add_argument("--no-sem-norm", action="store_true", help="use c = 1 instead of the calibration (3)")
    ap.add_argument("--reliability", action="store_true", help="optional chance-level gate on the semantic term (not in the paper)")
    ap.add_argument("--log-moves", action="store_true", help="count proposals / non-local moves against ground truth (Fig. 3, Table V)")
    ap.add_argument("--out", default=None, help="output jsonl (default: results/{dataset}.jsonl)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    llm.EVIDENCE, llm.EVIDENCE_SEED = args.evidence, args.seed
    core.RDM.merge_mode = args.merge_score

    ds = load(args.dataset)
    K = args.K or len(ds["label_names"])
    print(f"{args.dataset}: n={ds['n']} m={len(ds['edges'])} classes={len(ds['label_names'])} K={K}")
    t0 = time.time()
    E = node_embeddings(ds)
    print(f"embeddings {E.shape} ({time.time()-t0:.1f}s)")
    nbrs, deg = adjacency(ds)
    labels = np.asarray(ds["y"]) if args.log_moves else None

    t0 = time.time()
    init = louvain_init(ds, K, seed=args.seed)
    print(f"Louvain init: K0={init[1]} ({time.time()-t0:.1f}s)")
    res = Path(__file__).resolve().parent.parent / "results"
    (res / "preds").mkdir(parents=True, exist_ok=True)
    fout = open(Path(args.out) if args.out else res / f"{args.dataset}.jsonl", "a")

    def centroid_objective(pred, lam, scale):
        """(1 - lambda) Q_graph + lambda c Q_sem with the exact centroids of the final partition."""
        Kp = int(pred.max() + 1)
        o = RDM(GraphState(nbrs, deg, pred, Kp), E, _centroids(E, pred, Kp), lam)
        o.scale = scale
        return o.value()

    def record(name, pred, info, lam=None, t=None):
        ev = evaluate(ds, deg, pred)
        row = dict(dataset=args.dataset, method=name, lam=lam, seed=args.seed, K_target=K, tag=args.tag, time=t,
                   lazy=args.lazy, evidence=args.evidence, merge_score=args.merge_score,
                   sem_norm=not args.no_sem_norm, reliability=args.reliability, **ev,
                   **{k: v for k, v in info.items() if k != "descriptions"})
        if lam is not None and "sem_scale" in info:
            row["obj_cent"] = centroid_objective(pred, lam, info["sem_scale"])
        if "descriptions" in info:
            row["descriptions"] = info["descriptions"]
        print(f"  {name:14s} lam={lam}  K={ev['K']} NMI={ev['NMI']:.4f} ARI={ev['ARI']:.4f} "
              f"ACC={ev['ACC']:.4f} purity={ev['purity']:.4f} Q={ev['Q']:.4f}  ({t:.1f}s)")
        fout.write(json.dumps(row) + "\n"); fout.flush()
        np.save(res / "preds" / f"{args.dataset}_{name}_{lam}_{args.seed}_{args.tag}.npy", pred)

    for meth in args.methods.split(","):
        if meth == "louvain":
            t0 = time.time(); pred, info = run_louvain_k(ds, nbrs, deg, K, init, args.verbose)
            record(meth, pred, info, t=time.time() - t0)
        elif meth == "sn":
            t0 = time.time(); pred, info = run_sn_centroid(ds, nbrs, deg, E, K, init, verbose=args.verbose)
            record(meth, pred, info, t=time.time() - t0)
        elif meth in PROTO:
            for lam in args.lam:
                t0 = time.time()
                desc = None if meth == "semlocal" else Describer(ds, nbrs, E, args.llm_model, DOMAIN[args.dataset],
                                                                lazy_jaccard=args.lazy, seed=args.seed, verbose=True)
                pred, info = run_rdm(ds, nbrs, deg, E, K, init, lam, proto=PROTO[meth], describer=desc,
                                     max_iter=args.max_iter, reliability=args.reliability,
                                     normalize=not args.no_sem_norm, labels=labels, verbose=args.verbose)
                record(meth, pred, info, lam=lam, t=time.time() - t0)
        else:
            raise ValueError(f"unknown method {meth}; choose from {METHODS}")


if __name__ == "__main__":
    main()
