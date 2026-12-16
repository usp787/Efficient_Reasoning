#!/bin/bash
#SBATCH --job-name=er_prune_bench
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Submit from a directory containing this file, bench_{prune,torch}.py,
# prune_parity_vllm.py and chat_format.py. One allocation, no resubmission.
set -euo pipefail
umask 077
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
OUT=$ROOT/bench/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/bench_$SLURM_JOB_ID
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$ROOT/bench"
mkdir "$OUT" "$SAVE"
cp "$SLURM_SUBMIT_DIR"/{bench_prune.py,bench_torch.py,prune_parity_vllm.py,chat_format.py,bench_prune.slurm} "$OUT/"
cd "$OUT"
sha256sum ./*.py bench_prune.slurm | tee sources.sha256
cp ./*.py bench_prune.slurm sources.sha256 "$SAVE/"
cd "$ROOT/parity/12648679"
sha256sum -c <<'HASHES'
7545353673bbb8b7e3567259499f250ce16d1fe3e7679725372b1b8f832cfbc8  parity_vllm.json
f10829be21486577c2f5e2a5ea64caa0f0213dfa059a9c0bc2fca33704f886cc  parity_hf.json
HASHES
cd "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
timeout 15 flock -n "$OUT/locktest" -c true
CACHE=$ROOT/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$CACHE/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$CACHE/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$CACHE/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$CACHE/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 \
  APPTAINERENV_DO_NOT_TRACK=1 APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
  export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
fi

phase=setup
completed=none
finish() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ -n ${monitor:-} ]]; then
    kill "$monitor" 2>/dev/null
    wait "$monitor" 2>/dev/null
  fi
  shopt -s nullglob
  cp ./*.json gpu.csv "$SAVE/"
  echo "end=$(date -Is) phase=$phase last_completed=$completed rc=$rc"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > gpu.csv &
monitor=$!

# Separate processes release the previous model before changing engine or precision.
for phase in freeze v16 torch reference v32 v64 summary; do
  echo "== $phase start $(date -Is)"
  apptainer exec --nv --cleanenv -B /scratch "$SIF" "$EX/bin/python" -I -u \
    "$OUT/bench_prune.py" "$phase" "$ROOT" "$OUT"
  completed=$phase
  cp ./*.json "$SAVE/"
  echo "== $phase saved $(date -Is)"
done
