#!/bin/bash
# Recomputes every number of Section IV from results/ (no clustering, no API call) -> results/paper_tables.txt
# Needs the datasets (scripts/download_data.sh): Tables I, IV and Fig. 3 read the graphs and embeddings.
set -e
cd "$(dirname "$0")/../garden"
python3 paper_tables.py
