#!/bin/bash
#SBATCH --job-name=er_smoke_gpu
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# One H200 on gpu-short, at most 45 minutes. The first GPU job of the reproduction; it checks what the CPU setup job
# (12640624) could not:
#   0. node, driver and CUDA version; POSIX locks on /scratch from this node
#   1. training env (smoke_train.py): imports on a GPU node, Mistral boundary check + loss + one AdamW step, memory probe
#   2. inference env (smoke_vllm.py): vLLM 0.19.1 + Qwen teacher on 8 train questions, prompt_logprobs scoring
#   3. Transformers teacher forcing vs vLLM prompt_logprobs on the same sequences (smoke_parity.py)
# Steps run independently with their own time limits and print "STEP <name> PASS/FAIL", so one failure does not hide
# the others; STEPS selects a subset. Uses train questions only; the test split stays sealed.
# Job 12643960 (2026-12-15, d4053, 7m44s): vllm and parity passed; train-cli failed on a bad flag in this script and
# train-gpu on mslk (see TRENV below). After the fixes, train-cli passed in job 12644796 and train-gpu in 12644961.
# Per AGENTS.md: no automatic retries or requeue. A capacity failure is reported, not worked around.
set -uo pipefail
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
TR=$ROOT/envs/axolotl-0.21.1
EX=$ROOT/envs/vllm-extras
OUT=$ROOT/smoke/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
cp "$HOME"/efficient_reasoning/scripts/{chat_format,smoke_train,smoke_vllm,smoke_parity}.py "$OUT"/  # exact code, kept with results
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
# Select steps with `STEPS=train-cli:train-gpu sbatch smoke_gpu.slurm` (sbatch exports the environment by default).
# Not `--export=ALL,STEPS=a,b`: sbatch splits that list at commas, so job 12644796 ran train-cli only.
STEPS=${STEPS:-train-cli:train-gpu:vllm:parity}
STEPS=":${STEPS//[, ]/:}:"
step() {  # step <name> <minutes> <command...>
  local name=$1 min=$2; shift 2
  case "$STEPS" in *":$name:"*) ;; *) echo "STEP $name not selected"; return;; esac
  echo; echo "== STEP $name start $(date -Is)"
  local t=$SECONDS
  if timeout "${min}m" "$@"; then
    echo "STEP $name PASS ($((SECONDS - t))s)"
  else
    echo "STEP $name FAIL rc=$? ($((SECONDS - t))s; rc 124 = step time limit)"; FAILED+=("$name")
  fi
}

# Axolotl's launchers must come from the training env (see setup_envs.slurm), and its CLI must start on a GPU node.
step train-cli 6 $TRENV $AX bash -c 'axolotl --help > /dev/null && accelerate env | grep -m1 version && command -v accelerate'
step train-gpu 12 $TRENV $AX "$TR/bin/python" -I "$OUT/smoke_train.py" "$ROOT"
step vllm 15 $AX "$EX/bin/python" -I "$OUT/smoke_vllm.py" "$ROOT" "$OUT/vllm_scores.json"
if [ -s "$OUT/vllm_scores.json" ]; then
  step parity 8 $AX "$EX/bin/python" -I "$OUT/smoke_parity.py" "$ROOT" "$OUT/vllm_scores.json"
else
  case "$STEPS" in *":parity:"*) echo "STEP parity SKIPPED (no vLLM scores)"; FAILED+=(parity);; esac
fi

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo; echo "done $(date -Is); failed steps: ${FAILED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ]
