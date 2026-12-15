#!/bin/bash
# Model downloads on the transfer node (xfer.discovery.neu.edu): direct internet, working locks, and not a login node.
set -euo pipefail
ROOT=/scratch/zha.j/efficient_reasoning
FETCH="nice -n 10 /usr/bin/python3 -I $HOME/efficient_reasoning/scripts/fetch_hf.py"
log() { echo "[$(date -Is)] $*"; }
log "start on $(hostname)"
$FETCH model Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28 "$ROOT/models/Qwen2.5-7B-Instruct" &
P1=$!
# HF-format shards only; consolidated.safetensors (14.5 GB) duplicates the weights in Mistral's native layout.
$FETCH model mistralai/Mistral-7B-Instruct-v0.3 c170c708c41dac9275d15a8fff4eca08d52bab71 "$ROOT/models/Mistral-7B-Instruct-v0.3" --exclude consolidated.safetensors &
P2=$!
wait $P1; wait $P2
log "ALL MODEL DOWNLOADS DONE"
