#!/bin/bash
# Prep downloads (datasets, authors repo, models). Network/IO only; no GPU, no Slurm.
# Run on the transfer node xfer.discovery.neu.edu, NOT a login node: on 2026-12-15 a login-node bot killed the
# hashing step, and POSIX locks hung on /scratch from explorer-02. Models were fetched with download_models_xfer.sh.
# Uses fetch_hf.py (curl + hash verification) because POSIX locks hang on /scratch, which stalls `hf download`.
set -euo pipefail
ROOT=/scratch/zha.j/efficient_reasoning
FETCH="nice -n 19 /usr/bin/python3 -I $HOME/efficient_reasoning/scripts/fetch_hf.py"
mkdir -p "$ROOT"/{models,data/raw,repos,hf_cache,envs,outputs,logs,manifests}
log() { echo "[$(date -Is)] $*"; }

log "datasets"
$FETCH dataset greedy-token-pruner/gsm8k 98959e533540557a374b9478d9f010e77ddec200 "$ROOT/data/raw/greedy-token-pruner__gsm8k"
$FETCH dataset iamjanvijay/gsm8k        81e943f9e31be3c826559bb6b8f5870017734bb8 "$ROOT/data/raw/iamjanvijay__gsm8k"
$FETCH dataset openai/gsm8k             740312add88f781978c0658806c59bc2815b9866 "$ROOT/data/raw/openai__gsm8k"

log "repo greedy-token-pruner @ 6c7e75a"
if [ ! -d "$ROOT/repos/greedy-token-pruner/.git" ]; then
  git clone --quiet https://github.com/iamjanvijay/greedy-token-pruner.git "$ROOT/repos/greedy-token-pruner"
fi
git -C "$ROOT/repos/greedy-token-pruner" -c advice.detachedHead=false checkout --quiet 6c7e75a66051b8c354755659e02a5993d406447c
log "repo HEAD $(git -C "$ROOT/repos/greedy-token-pruner" rev-parse HEAD)"

log "models (in parallel)"
$FETCH model Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28 "$ROOT/models/Qwen2.5-7B-Instruct" &
P1=$!
# HF-format shards only; consolidated.safetensors (14.5 GB) duplicates the weights in Mistral's native layout.
$FETCH model mistralai/Mistral-7B-Instruct-v0.3 c170c708c41dac9275d15a8fff4eca08d52bab71 "$ROOT/models/Mistral-7B-Instruct-v0.3" --exclude consolidated.safetensors &
P2=$!
wait $P1; wait $P2
log "ALL DOWNLOADS DONE"
