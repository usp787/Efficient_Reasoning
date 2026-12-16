#!/bin/bash
#SBATCH --job-name=er_prune_calib
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# End-to-end pruning calibration (see prune_calib.py). Submit from a directory holding this file and the scripts in
# FILES. One allocation, no resubmission (AGENTS.md). Optional phases (vllm_loop, fp32check) may fail without
# stopping the rest; any failed phase makes the job exit 1 after results are copied.
set -euo pipefail
umask 077
START=$(date +%s)
END=$((START + 7200 - 240))          # wall limit minus four minutes for copying
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
OUT=$ROOT/calib/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/calib_$SLURM_JOB_ID
FILES=(prune_calib.py prune_greedy.py bench_prune.py bench_torch.py prune_parity_vllm.py chat_format.py prune_calib.slurm)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$ROOT/calib"
mkdir "$OUT" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$OUT/"; done
cd "$OUT"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
cd "$ROOT/parity/12648679"
sha256sum -c <<'HASHES'
7545353673bbb8b7e3567259499f250ce16d1fe3e7679725372b1b8f832cfbc8  parity_vllm.json
f10829be21486577c2f5e2a5ea64caa0f0213dfa059a9c0bc2fca33704f886cc  parity_hf.json
HASHES
cd "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv || true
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
FAILED=()
monitors=()
finish() {
  local rc=$?
  trap - EXIT
  set +e
  for m in "${monitors[@]}"; do kill "$m" 2>/dev/null; wait "$m" 2>/dev/null; done
  shopt -s nullglob
  cp ./*.json gpu.csv gpu_ext.csv gpu_ext.err "$SAVE/" 2>/dev/null
  mkdir -p "$SAVE/paths" && cp paths/*.json "$SAVE/paths/" 2>/dev/null
  [[ $rc -eq 0 && ${#FAILED[@]} -gt 0 ]] && rc=1
  echo "end=$(date -Is) phase=$phase failed=${FAILED[*]:-none} rc=$rc"
  exit "$rc"
}
trap finish EXIT
# Basic fields as in job 12653874, plus clocks, power and throttle reasons to compare nodes (the extended query
# runs separately so an unsupported field cannot stop the basic log).
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > gpu.csv &
monitors+=($!)
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu \
  --format=csv -l 2 > gpu_ext.csv 2> gpu_ext.err &
monitors+=($!)

run() {  # run <phase> <required 0|1> <timeout seconds> [deadline, Unix time]
  local name=$1 required=$2 limit=$3 deadline=${4:-inf} rc=0
  phase=$name
  echo "== $name start $(date -Is) timeout=${limit}s deadline=$deadline"
  timeout "$limit" env APPTAINERENV_DEADLINE="$deadline" apptainer exec --nv --cleanenv -B /scratch "$SIF" \
    "$EX/bin/python" -I -u "$OUT/prune_calib.py" "$name" "$ROOT" "$OUT" || rc=$?
  cp ./*.json "$SAVE/" 2>/dev/null || true
  echo "== $name end $(date -Is) rc=$rc"
  if [[ $rc -ne 0 ]]; then
    FAILED+=("$name")
    if [[ $required -eq 1 ]]; then exit "$rc"; fi
  fi
}

run freeze 1 600
run vllm_loop 0 540
PRUNE_DEADLINE=$((END - 20 * 60))
run prune 1 $((PRUNE_DEADLINE - $(date +%s) + 300)) "$PRUNE_DEADLINE"
FP32_DEADLINE=$((END - 4 * 60))
run fp32check 0 $((FP32_DEADLINE - $(date +%s) + 120)) "$FP32_DEADLINE"
run summary 0 300
