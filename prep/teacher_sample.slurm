#!/bin/bash
#SBATCH --job-name=er_teacher
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Teacher sampling on the 6,973 train questions, then selection and filters (see teacher_sample.py). Submit from a
# directory holding this file, teacher_sample.py and chat_format.py. One allocation, no resubmission (AGENTS.md).
# Finished chunks stay in RUN, a fixed directory, so a later job submitted by hand resumes at the first missing one;
# teacher_sample.py refuses a RUN whose stored settings differ from its own.
set -euo pipefail
umask 077
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
RUN=$ROOT/teacher/qwen2.5-7b-instruct_train_n10_t0.7
CODE=$ROOT/teacher/code_$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/teacher_$SLURM_JOB_ID
FILES=(teacher_sample.py chat_format.py teacher_sample.slurm)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$RUN" "$CODE"
mkdir "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$CODE/"; done
cd "$CODE"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
cd "$RUN"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
timeout 15 flock -n "$CODE/locktest" -c true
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
monitor=
finish() {
  local rc=$?
  trap - EXIT
  set +e
  [[ -n $monitor ]] && { kill "$monitor" 2>/dev/null; wait "$monitor" 2>/dev/null; }
  cp config.json generate_log.jsonl select_summary.json "$SAVE/" 2>/dev/null
  cp "$CODE/gpu.csv" "$SAVE/" 2>/dev/null
  # Small enough to keep outside scratch: the accepted pool, and every raw sample compressed.
  [[ -s pool.jsonl ]] && gzip -c pool.jsonl > "$SAVE/pool.jsonl.gz"
  ls raw/chunk_*.jsonl > /dev/null 2>&1 && tar -czf "$SAVE/raw.tar.gz" raw/chunk_*.jsonl
  echo "end=$(date -Is) phase=$phase rc=$rc chunks=$(ls raw/chunk_*.jsonl 2>/dev/null | wc -l)"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,power.draw --format=csv -l 5 > "$CODE/gpu.csv" &
monitor=$!

for phase in generate select; do
  echo "== $phase start $(date -Is)"
  apptainer exec --nv --cleanenv -B /scratch "$SIF" "$EX/bin/python" -I -u "$CODE/teacher_sample.py" "$phase" "$ROOT" "$RUN"
  echo "== $phase end $(date -Is)"
done
