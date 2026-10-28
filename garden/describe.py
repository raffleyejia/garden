"""Post-hoc descriptions of saved partitions, used for Table V 'Correct dest.' (EQ4-1).
Descriptions are generated exactly as GARDEN generates them in the loop (same documents, prompt and candidate
selection; Section III-B) for every community with at least n_min = 5 nodes. No LLM judge is involved.
Usage: python describe.py --dataset cora [--method semlocal] [--tag main]
Appends to results/desc_{dataset}.jsonl one row per partition: dataset, method, seed, tag, pred_file, descriptions."""
import argparse
import json
from pathlib import Path

import numpy as np

from data import load, node_embeddings, adjacency
from llm import Describer
from run import DOMAIN

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DOMAIN))
    ap.add_argument("--method", default="semlocal")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--llm-model", default="claude-haiku-4-5")
    ap.add_argument("--min-size", type=int, default=5)
    args = ap.parse_args()
    ds = load(args.dataset); E = node_embeddings(ds); nbrs, _ = adjacency(ds)
    outp = RES / f"desc_{args.dataset}.jsonl"
    done = {json.loads(l)["pred_file"] for l in open(outp)} if outp.exists() else set()
    with open(outp, "a") as fout:
        for s in args.seeds:
            lam = "None" if args.method in ("louvain", "sn") else "0.5"
            pf = f"{args.dataset}_{args.method}_{lam}_{s}_{args.tag}.npy"
            if pf in done:
                continue
            pred = np.load(RES / "preds" / pf)
            sizes = np.bincount(pred)
            big = np.flatnonzero(sizes >= args.min_size)
            d = Describer(ds, nbrs, E, args.llm_model, DOMAIN[args.dataset], verbose=False)
            d.update(pred, big)
            texts = d.texts()
            row = dict(dataset=args.dataset, method=args.method, seed=s, tag=args.tag, pred_file=pf,
                       descriptions={int(c): texts[c] for c in big})
            fout.write(json.dumps(row) + "\n"); fout.flush()
            print(f"  {pf}: {len(big)} communities described")


if __name__ == "__main__":
    main()
