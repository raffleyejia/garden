"""Language-model latency of GARDEN (Cost paragraph). The timing runs (tag cost) read every description from the
prompt cache, so their times exclude the language model. This script measures that part with real API calls: for
each (dataset, seed) it takes the number of description requests per iteration recorded in the cost run
(llm_batches in results/{ds}.jsonl) and sends batches of the same sizes, 8 in parallel as Describer does, using real
prompts of that dataset from the cache. Nothing is written to the cache and no clustering is run.
Writes results/latency_bench.jsonl (one row per run) and results/summary_latency.md.
Usage (needs ANTHROPIC_API_KEY): python latency_bench.py [--datasets ...] [--seeds ...]   |   --summary (no API call)"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

import llm
from llm import SYSTEM, SCHEMA, client
from run import DOMAIN

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODEL = "claude-haiku-4-5"
NAME = {"cora": "Cora", "citeseer": "CiteSeer", "wikics": "WikiCS", "arxiv": "ogbn-arxiv"}


def batches_from_runs():
    B = {}
    for ds in NAME:
        p = RES / f"{ds}.jsonl"
        if p.exists():
            for r in map(json.loads, open(p)):
                if r["tag"] == "cost" and r["method"] == "garden":
                    B[(ds, r["seed"])] = r["llm_batches"]
    return B


def prompt_pool(ds):
    """real user messages of this dataset from the cache (same model, current prompt version)"""
    dom = DOMAIN[ds]
    pool = []
    for f in sorted(llm.CACHE.glob("*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("model") == MODEL and r.get("prompt_version") == llm.PROMPT_VERSION and "prompt" in r \
                and f"community of a {dom}." in r["prompt"]:
            pool.append(r["prompt"])
    return pool


def one_call(msg):
    """identical request to llm.generate_candidates, but no cache read or write"""
    t0 = time.perf_counter()
    resp = client().messages.create(model=MODEL, max_tokens=1024, system=SYSTEM,
                                    output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                    messages=[{"role": "user", "content": msg}])
    return time.perf_counter() - t0, resp.usage.input_tokens, resp.usage.output_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "wikics", "arxiv"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--summary", action="store_true", help="only rewrite summary_latency.md")
    args = ap.parse_args()
    if args.summary:
        summarize(); return
    B = batches_from_runs()
    out = open(RES / "latency_bench.jsonl", "a")
    rng = np.random.default_rng(0)
    for ds in args.datasets:
        pool = prompt_pool(ds)
        print(f"{ds}: {len(pool)} cached prompts", flush=True)
        for s in args.seeds:
            sizes = B.get((ds, s))
            if not sizes:
                print(f"  seed {s}: no cost run in results/, skipped"); continue
            walls, lats, tin, tout = [], [], 0, 0
            for b in sizes:
                if b == 0:
                    walls.append(0.0); continue
                msgs = [pool[i] for i in rng.choice(len(pool), size=b, replace=False)]
                t0 = time.perf_counter()
                with ThreadPoolExecutor(args.workers) as ex:
                    res = list(ex.map(one_call, msgs))
                walls.append(time.perf_counter() - t0)
                for lat, i, o in res:
                    lats.append(lat); tin += i; tout += o
            row = dict(dataset=ds, seed=s, batches=sizes, calls=int(sum(sizes)), batch_wall=[round(w, 2) for w in walls],
                       llm_wall=round(sum(walls), 2), call_latency_mean=round(float(np.mean(lats)), 3),
                       call_latency_median=round(float(np.median(lats)), 3), input_tokens=tin, output_tokens=tout,
                       date=time.strftime("%Y-%m-%d %H:%M:%S"))
            out.write(json.dumps(row) + "\n"); out.flush()
            print(f"  seed {s}: {row['calls']} calls, LLM wall {row['llm_wall']:.1f} s, "
                  f"per call {row['call_latency_median']:.2f} s (median), tokens in {tin} out {tout}", flush=True)
    summarize()


def summarize():
    rows = {}
    for r in map(json.loads, open(RES / "latency_bench.jsonl")):
        rows[(r["dataset"], r["seed"])] = r                     # last measurement per run
    comp = {}
    for ds in NAME:
        p = RES / f"{ds}.jsonl"
        if p.exists():
            t = [r["time"] for r in map(json.loads, open(p)) if r["tag"] == "cost" and r["method"] == "garden"]
            if t:
                comp[ds] = float(np.mean(t))
    lines = ["# Language-model latency of GARDEN runs", "",
             "| dataset | seeds | calls/run | LLM wall per run (s) | mean | per-call latency (median, s) | tokens in/out per call | compute time (cached) | compute + LLM |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds in NAME:
        R = [rows[k] for k in sorted(rows) if k[0] == ds]
        if not R:
            continue
        w = np.array([r["llm_wall"] for r in R]); calls = np.mean([r["calls"] for r in R])
        lat = np.median([r["call_latency_median"] for r in R])
        tin = sum(r["input_tokens"] for r in R) / sum(r["calls"] for r in R)
        tout = sum(r["output_tokens"] for r in R) / sum(r["calls"] for r in R)
        c = comp.get(ds)
        lines.append(f"| {NAME[ds]} | {''.join(str(r['seed']) for r in R)} | {calls:.0f} | {', '.join(f'{x:.0f}' for x in w)} | "
                     f"{w.mean():.1f} | {lat:.2f} | {tin:.0f} / {tout:.0f} | {'' if c is None else f'{c:.1f} s'} | "
                     f"{'' if c is None else f'{c + w.mean():.1f} s'} |")
    dates = sorted(r["date"] for r in rows.values())
    lines += ["", f"Measured {dates[0]} – {dates[-1]} {MODEL}, 8 parallel requests per batch, real prompts from the cache."]
    txt = "\n".join(lines) + "\n"
    (RES / "summary_latency.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
