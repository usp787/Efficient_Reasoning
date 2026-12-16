#!/bin/bash
#SBATCH --job-name=er_prune_parity
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# One H200 on gpu-short, at most 90 minutes. Pruning correctness before any pruning at scale (plan section 3):
#   1. parity-vllm (prune_parity_vllm.py): greedy JOINT pruning to 70% on 8 short train cases with vLLM, the authors'
#      own function as a fidelity check, the authors' published deletion order, batch-composition effects
#   2. parity-hf (prune_parity_hf.py): FP32 Transformers rescoring of every candidate at the scheduled steps; vLLM and
#      FP32 must agree on every unambiguous winner (FP32 margin > 0.5 nats). 35-minute scoring budget.
#   3. fp32-master (smoke_fp32master.py): memory and speed of the chosen training precision, bf16 compute with fp32
#      master weights, on Mistral. Last, so it cannot delay the pruning checks.
# Train questions only; the test split stays sealed. Same environment handling as smoke_gpu.slurm.
# Per AGENTS.md: no automatic retries or requeue. A capacity failure is reported, not worked around.
# Job 12648679 (16 Dec 2026, d4053): every pruning step ran to completion. parity-hf passed: 81 of 89 winners agreed,
# including 67 of 67 unambiguous ones. fp32-master passed: peak 122 GiB at 16 x 2048 tokens. parity-vllm's final
# fidelity assertion failed because vLLM's scores are not reproducible run to run: rerunning the authors' function
# on case 1 diverged at step 24, a 0.49-nat near-tie. See README.
set -uo pipefail
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
TR=$ROOT/envs/axolotl-0.21.1
EX=$ROOT/envs/vllm-extras
OUT=$ROOT/parity/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
cp "$HOME"/efficient_reasoning/scripts/{chat_format,prune_parity_vllm,prune_parity_hf,smoke_fp32master}.py "$OUT"/  # exact code, kept with results
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) partition=${SLURM_JOB_PARTITION:-?} gpus=${CUDA_VISIBLE_DEVICES:-?} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi | grep -m1 "CUDA Version"

# 0. Locks hung on the login node (2026-12-15) but worked on xfer-00 and CPU node c0596. vLLM, triton and torch.compile
#    caches use file locks, so if they hang here, put the caches on node-local disk and say so.
CACHE=$ROOT/cache
LT=$ROOT/logs/locktest_${SLURM_JOB_ID:-local}
if timeout 15 flock -n "$LT" -c true; then
  echo "LOCKTEST scratch flock OK"
else
  echo "LOCKTEST scratch flock FAILED/HUNG rc=$? on $(hostname -s); caches moved to node-local ${TMPDIR:-/tmp}"
  CACHE=${TMPDIR:-/tmp}/er_cache_${SLURM_JOB_ID:-local}
fi
rm -f "$LT"
mkdir -p "$CACHE"/{hf,vllm,triton,inductor,xdg}

export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$CACHE/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 \
  APPTAINERENV_VLLM_CACHE_ROOT=$CACHE/vllm APPTAINERENV_TRITON_CACHE_DIR=$CACHE/triton \
  APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor APPTAINERENV_XDG_CACHE_HOME=$CACHE/xdg \
  APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 APPTAINERENV_AXOLOTL_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1
# --cleanenv drops Slurm's GPU selection; pass it on explicitly (as ~/cs6120/.../demo_apptainer.slurm does).
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
AX="apptainer exec --nv --cleanenv -B /scratch $SIF"
# Training env only: mslk 1.1.1+cu126 (pulled in by xformers; the newest mslk built for CUDA 12) was compiled against an
# older torch and cannot load with torch 2.14.1 (missing c10 symbols; job 12643960). torchao and peft then fail to
# import, and transformers cannot load any model. MSLK_PYTHON_ONLY=1 is mslk's own switch for skipping the native
# library; xformers falls back to it by itself. Only mslk's float8/nvfp4 and Blackwell kernels are lost; BF16 SFT on
# H200 does not use them.
TRENV="env APPTAINERENV_MSLK_PYTHON_ONLY=1 APPTAINERENV_PREPEND_PATH=$TR/bin"


FAILED=()
step() {  # step <name> <minutes> <command...>
  local name=$1 min=$2; shift 2
  echo; echo "== STEP $name start $(date -Is)"
  local t=$SECONDS
  if timeout "${min}m" "$@"; then
    echo "STEP $name PASS ($((SECONDS - t))s)"
  else
    echo "STEP $name FAIL rc=$? ($((SECONDS - t))s; rc 124 = step time limit)"; FAILED+=("$name")
  fi
}

step parity-vllm 25 $AX "$EX/bin/python" -I "$OUT/prune_parity_vllm.py" "$ROOT" "$OUT/parity_vllm.json"
if [ -s "$OUT/parity_vllm.json" ]; then  # written after every case, so a partial vLLM run is still compared
  step parity-hf 45 $AX "$EX/bin/python" -I "$OUT/prune_parity_hf.py" "$ROOT" "$OUT/parity_vllm.json" 35 "$OUT/parity_hf.json"
else
  echo "STEP parity-hf SKIPPED (no vLLM results)"; FAILED+=(parity-hf)
fi
step fp32-master 10 $TRENV $AX "$TR/bin/python" -I "$OUT/smoke_fp32master.py" "$ROOT"

mkdir -p "$HOME/efficient_reasoning/manifests/parity_${SLURM_JOB_ID:-local}"
cp "$OUT"/*.json "$HOME/efficient_reasoning/manifests/parity_${SLURM_JOB_ID:-local}/" 2>/dev/null
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo; echo "done $(date -Is); failed steps: ${FAILED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ]
