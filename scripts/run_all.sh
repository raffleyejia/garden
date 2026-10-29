#!/bin/bash
# Full clustering protocol of Section IV, then the paper tables.
#   bash scripts/run_all.sh                      # all four datasets, seeds 0-4
#   bash scripts/run_all.sh cora citeseer        # selected datasets
# With the shipped cache/ every request is a cache hit and no API key is needed; a request that is not in the cache
# stops the run with an error unless ANTHROPIC_API_KEY is set. Finished runs are skipped, so the script can be
# restarted after an interruption. Every cache key that is read is logged to cache_used.txt (see prune_cache.py).
# Order of magnitude on an Apple M5 laptop: Cora/CiteSeer/WikiCS together about 1 h, ogbn-arxiv about 7 h.
set -e
cd "$(dirname "$0")/../garden"
DATASETS=${@:-cora citeseer wikics arxiv}
SEEDS="0 1 2 3 4"
export GARDEN_CACHE_LOG="$(cd .. && pwd)/cache_used.txt"
[ -n "$ANTHROPIC_API_KEY" ] && echo "note: ANTHROPIC_API_KEY is set; cache misses will call the API" \
                            || echo "cache only (no ANTHROPIC_API_KEY): a cache miss stops the run"
done_run() { [ -f "../results/preds/$1" ]; }          # partition file of a finished run
stamp() { echo "### $(date '+%H:%M:%S') $*"; }

stamp "self-tests"
python3 test_cache.py
python3 selftest.py cora

for D in $DATASETS; do
  for s in $SEEDS; do
    if done_run "${D}_desc-nl_0.5_${s}_main.npy"; then stamp "$D seed $s main: done, skipped"; else
      stamp "$D seed $s main: Tables II-V, Fig. 3"
      python3 run.py --dataset $D --seed $s --tag main --log-moves \
        --methods louvain,sn,semlocal,semlocal-desc,garden,centroid-nl,desc-nl
    fi
    if done_run "${D}_garden_1.0_${s}_lambda.npy"; then stamp "$D seed $s lambda: done, skipped"; else
      stamp "$D seed $s lambda sweep: Fig. 4"
      python3 run.py --dataset $D --seed $s --tag lambda --methods garden --lam 0.0 0.1 0.3 0.7 0.9 1.0
    fi
    if [ $D = cora ] || [ $D = citeseer ]; then
      for EV in centroid random; do
        done_run "${D}_garden_0.5_${s}_ev-${EV}.npy" && continue
        stamp "$D seed $s EQ5 document selection: $EV"
        python3 run.py --dataset $D --seed $s --tag ev-$EV --methods garden --evidence $EV
      done
    fi
    if [ $D != arxiv ] && ! done_run "${D}_garden_0.5_${s}_merge-exact.npy"; then
      stamp "$D seed $s EQ5 merge score: exact centroids"
      python3 run.py --dataset $D --seed $s --tag merge-exact --methods garden --merge-score exact
    fi
  done
  stamp "$D post-hoc descriptions of the SemLocal partitions: Fig. 3"
  python3 describe.py --dataset $D
done

stamp "tables"
python3 paper_tables.py $DATASETS
stamp "DONE  -> results/paper_tables.txt"
