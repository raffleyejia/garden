# GARDEN: Graph-Aware Refinement with Description-guided Expansion for text-attributed Network clustering

Code, cached language-model responses and result logs for the paper. Every number of Section IV can be
recomputed from `results/` without any API call (`scripts/reproduce_tables.sh`), and every clustering run can be
re-executed from the shipped cache (`scripts/run_all.sh`): with `cache/`, the runs of the paper make no API call
and return the archived partitions.

## Layout

```
garden/        source code (see table below)
scripts/       download_data.sh, run_all.sh (clustering protocol), reproduce_tables.sh (paper tables),
               measure_cost.sh (running times of the Cost paragraph)
data/          datasets (download with scripts/download_data.sh); MiniLM embedding caches for Cora/CiteSeer/WikiCS
cache/         language-model responses keyed by the exact prompt: 11,713 description generations (Claude Haiku 4.5)
results/       {dataset}.jsonl        one line per clustering run (metrics, settings, move statistics, LLM calls)
               desc_{dataset}.jsonl   post-hoc descriptions of the final SemLocal partitions (Table V)
               preds/                 final partitions  {dataset}_{method}_{lambda}_{seed}_{tag}.npy
               paper_tables.txt       every table and text number of Section IV, next to the value in the paper
               environment.txt        machine and package versions of the timing runs
               latency_bench.jsonl    language-model latency per run (summary_latency.md)
```

| file | role |
|---|---|
| `data.py` | dataset loading, adjacency lists, all-MiniLM-L6-v2 embeddings (cached in `data/{dataset}/emb_minilm.npy`) |
| `core.py` | `GraphState`; objectives `Modularity`, `SNModularity`, `RDM` (graph modularity + centroid-based semantic margin, Eq. (6)), `RDMAgree` (agreement-guided non-local candidate); `local_move`, `merge_to_k` (fixed-prototype or exact merge score) |
| `methods.py` | `louvain_init` (initial partition), `run_louvain_k`, `run_sn_centroid`, `run_rdm` (Algorithm 1 and its variants) |
| `llm.py` | document selection, description generation, description scoring, lazy refresh, prompt cache |
| `evaluate.py` | NMI / ARI / ACC (Hungarian matching) / purity / Q_graph |
| `run.py` | clustering CLI; appends to `results/{dataset}.jsonl` and saves the partition |
| `describe.py` | post-hoc descriptions of saved partitions (Table V, Correct dest.) |
| `paper_tables.py` | Tables I–VII, the numbers in the text, footnote 2 and the Cost paragraph, compared with the paper |
| `latency_bench.py` | language-model latency of the GARDEN runs (real API calls, nothing cached) |
| `prune_cache.py` | keeps in `cache/` only the entries read by the protocol |
| `test_cache.py`, `selftest.py` | cache-consistency tests with a fake LLM; Example 1 of the paper, exact merge score, document selection. Both must print `ALL PASS` |

## Method names (`--methods`) and paper names

| `--methods` | paper |
|---|---|
| `louvain` | Louvain |
| `sn` | SN-modularity |
| `semlocal` | SemLocal (objective (6), centroid prototypes, adjacent-community moves) |
| `semlocal-desc` | SemLocal-Desc (description prototypes; centroids for communities below n_min nodes) |
| `garden` | **GARDEN** (centroid prototypes + agreement-guided non-local candidate) |
| `centroid-nl` | Centroid-NL (non-local candidate from the centroid view alone, Table VI) |
| `desc-nl` | Description-NL (non-local candidate from the description view alone, Table VI) |

Tags in `results/`:

| `--tag` | runs | used for |
|---|---|---|
| `main` | all methods, λ = 0.5, seeds 0–4, with `--log-moves` | Tables II–VI, footnote 2 |
| `lambda` | `garden`, λ ∈ {0, 0.1, 0.3, 0.7, 0.9, 1} | Table VII (λ = 0.5 from `main`) |
| `ev-centroid`, `ev-random` | `garden` with `--evidence centroid` / `random` (Cora, CiteSeer) | EQ5, document selection |
| `merge-exact` | `garden` with `--merge-score exact` (Cora, CiteSeer, WikiCS) | EQ5, merge score |
| `cost` | `semlocal`, `garden`, one process at a time | Cost paragraph |

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh          # ~1 GB, mostly ogbn-arxiv
cd garden
python3 test_cache.py                  # ALL PASS
python3 selftest.py                    # ALL PASS
```

Tested with Python 3.11 on macOS (Apple M5, 24 GB). Run one clustering process at a time.
An API key (`export ANTHROPIC_API_KEY=...`) is needed only on a cache miss (see "Determinism").

## Reproducing the paper

**Tables only (no clustering, no API call):**

```
bash scripts/reproduce_tables.sh
```

writes `results/paper_tables.txt`: the LaTeX rows of Tables I–VII, the numbers quoted in the text of Section IV
(paired wins, trapping ranges and standard deviations, proposal ratios, the λ trade-off, document selection and
merge score), footnote 2, the small-community statistics of Section III-B and the Cost paragraph, followed by a
comparison of each value with the paper. The datasets must be downloaded first.

**Full clustering protocol** (all methods, five seeds, λ sweep, EQ5 variants, post-hoc descriptions, tables):

```
bash scripts/run_all.sh                # or: bash scripts/run_all.sh cora citeseer
```

Finished runs are skipped, so the script can be restarted after an interruption. To repeat a run, delete its
`.npy` file in `results/preds/`; `run.py` appends a new row and the scripts use the last row of each run.
Individual runs:

```
cd garden
python3 run.py --dataset cora --methods garden --seed 0
python3 run.py --dataset cora --methods louvain,sn,semlocal,semlocal-desc,garden,centroid-nl,desc-nl --seed 0 --log-moves
python3 run.py --dataset cora --methods garden --lam 0.0 0.1 0.3 0.7 0.9 1.0 --seed 0 --tag lambda
python3 run.py --dataset cora --methods garden --evidence centroid --seed 0 --tag ev-centroid
python3 run.py --dataset cora --methods garden --merge-score exact --seed 0 --tag merge-exact
python3 describe.py --dataset cora
```

The defaults are the settings of the paper: λ = 0.5 (`--lam`), T = 6 (`--max-iter`), τ = 0.9 (`--lazy`),
K = number of classes (`--K`), c calibrated by Eq. (8) (`--no-sem-norm` sets c = 1), graph-aware document
selection (`--evidence graph`), fixed-prototype merge score (`--merge-score frozen`), Claude Haiku 4.5
(`--llm-model claude-haiku-4-5`). `--reliability` enables an optional chance-level gate on the semantic term
that is not part of the paper; it is off by default. `--log-moves` counts proposals and non-local moves against
the ground truth (Tables V and VI); the labels never enter a decision.

The remaining hyper-parameters of Section III are constants in the code: n_min = 5 (`min_llm_size` in
`methods.py`); r0 = 40, r = 10, θ = 0.8 and 500 characters per document (`representative_docs` in `llm.py`);
q = 3, L = 20 (`generate_candidates`); n_U = 512 (`select_candidate`); 20 node passes per iteration
(`local_move` in `core.py`).

**Running times** (Cost paragraph):

```
bash scripts/measure_cost.sh           # SemLocal and GARDEN, descriptions from the cache
cd garden && python3 latency_bench.py  # language-model part, real API calls (needs a key)
```

## Determinism and the language-model cache

* The initial Louvain partition and the node visiting order are seeded by `--seed`; the remaining randomness
  is the language model.
* Every generation request is cached under `sha1("v3" + model + system prompt + user message)`. The user
  message contains the selected documents, the community size, the domain line, q and L, so an identical
  request never reaches the API. With the shipped `cache/` and embedding caches, re-running any configuration
  of the paper makes zero API calls and returns the archived partition. Without `ANTHROPIC_API_KEY`, a cache
  miss stops the run with an error instead of calling the API.
* ogbn-arxiv embeddings are recomputed on first use (they are too large to ship). Floating-point differences
  in a recomputed embedding can change the selected documents of a community and therefore miss the cache for
  that community; the description is then generated anew (the API exposes no sampling seed for this model),
  and ogbn-arxiv results can differ slightly from the archived ones.

## Result file formats

`results/{dataset}.jsonl`, one row per run: `dataset, method, lam, seed, K_target, tag, time` (seconds),
settings `lazy, evidence, merge_score, sem_norm, reliability`, metrics `K, NMI, ARI, ACC, purity, Q`, and
`K0` (communities of the initial partition), `iters`, `sem_scale` (c), `Qsem`, `obj_cent` (objective (6) with
the exact centroids of the final partition), `llm_calls`, `llm_batches` (requests per iteration), `first_iter`
(communities below n_min at the start, emptied by node moves, and left after the first merge),
`moves{proposals, proposals_nonlocal, proposals_correct, moves_nonlocal, moves_match, passes, cap_hits}`, and
`descriptions` (final description of each community).

`results/desc_{dataset}.jsonl`, one row per partition: `dataset, method, seed, tag, pred_file,
descriptions{community: text}` for every community with at least n_min nodes.

## Datasets

Cora, CiteSeer and WikiCS come from the Hugging Face dataset `Graph-COM/Text-Attributed-Graphs`
(raw texts, labels, edges); ogbn-arxiv from OGB with the official `titleabs.tsv`. Graphs are undirected with
self-loops and duplicate edges removed; disconnected components are kept.
