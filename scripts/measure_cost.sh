#!/bin/bash
# Running times of the Cost paragraph: SemLocal and GARDEN, lambda = 0.5, seeds 0-4, descriptions from the cache.
# Run on mains power with other applications closed:  bash scripts/measure_cost.sh
# The language-model part is measured separately with real API calls: python3 garden/latency_bench.py
cd "$(dirname "$0")/../garden"
unset ANTHROPIC_API_KEY                      # every description must come from the cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
{
  echo "date: $(date)"
  if [ "$(uname)" = Darwin ]; then
    sw_vers; echo "cpu: $(sysctl -n machdep.cpu.brand_string)"; echo "model: $(sysctl -n hw.model)"
    echo "cores: $(sysctl -n hw.ncpu)"; echo "memory_GB: $(( $(sysctl -n hw.memsize) / 1073741824 ))"
  else
    uname -a; echo "cores: $(nproc)"; grep MemTotal /proc/meminfo
  fi
  python3 -V
  python3 -c "import torch, numpy, networkx, sentence_transformers as st; print('torch', torch.__version__, '| numpy', numpy.__version__, '| networkx', networkx.__version__, '| sentence-transformers', st.__version__)"
} > ../results/environment.txt 2>&1
cat ../results/environment.txt
for D in cora citeseer wikics arxiv; do for s in 0 1 2 3 4; do
  echo "### $(date '+%H:%M:%S') $D seed $s"
  python3 run.py --dataset $D --methods semlocal,garden --seed $s --tag cost || echo "!!! FAILED: $D seed $s"
done; done
python3 latency_bench.py --summary 2>/dev/null || true
python3 paper_tables.py > /dev/null && grep -A8 "^## Cost" ../results/paper_tables.txt
