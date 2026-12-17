#!/bin/bash
#SBATCH --job-name=er_prune_pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Pilot greedy JOINT pruning, one shard per job (see prune_pilot.py). The two shards run one after the other:
#   J0=$(sbatch --parsable prune_pilot.slurm 0)
#   sbatch --dependency=afterok:$J0 --kill-on-invalid-dep=yes prune_pilot.slurm 1
# Submit from a directory holding this file and FILES, and leave it unchanged until both jobs end. A failed phase
# makes the job exit 1, which cancels the dependent job. Nothing is resubmitted automatically (AGENTS.md).
set -euo pipefail
umask 077
SHARD=${1:?usage: sbatch prune_pilot.slurm <shard>}
START=$(date +%s)
END=$((START + 21600 - 300))         # wall limit minus five minutes for copying
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
RUN=$ROOT/pilot_prune/pilot256_joint  # shared by both shards: states, paths, snapshots
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/pilot_prune_$SLURM_JOB_ID
FILES=(prune_pilot.py prune_calib.py prune_greedy.py bench_prune.py bench_torch.py prune_parity_vllm.py chat_format.py
       prune_pilot.slurm)
SCORER=(bench_torch.py bench_prune.py prune_greedy.py)
echo "job=$SLURM_JOB_ID shard=$SHARD node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$RUN/jobs" "$RUN/paths"
exec 9> "$RUN/.lock"
flock -n 9 || { echo "another job is using $RUN"; exit 1; }
mkdir "$JOB" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$JOB/"; done
cd "$JOB"
sha256sum "${FILES[@]}" | tee sources.sha256
# The scorer must be the same in every job of this run, so deletion decisions stay comparable across shards.
if [[ -f $RUN/scorer.sha256 ]]; then sha256sum -c "$RUN/scorer.sha256"; else sha256sum "${SCORER[@]}" > "$RUN/scorer.sha256"; fi
cp "${FILES[@]}" sources.sha256 "$SAVE/"
cd "$ROOT"
sha256sum -c <<'HASHES'
8dd8b8a7870bd3aeb715fd68c46c741a4ffa1a59a1c9d3ef48aaf6c29ba39064  teacher/qwen2.5-7b-instruct_train_n10_t0.7/pool.jsonl
b4d3b7b9747fff5c87cdac49d620f07239fc5a9bd26caab463c74b27adfd559b  teacher/qwen2.5-7b-instruct_train_n10_t0.7/select_summary.json
f35da8516c5022f2d035aa0353ff0f06b5b018741b1c88623a7f4df0575b8f3f  calib/12662211/summary.json
186585dc544202e68afc1507c3fea4a0198508b9c48cbd2771d02d7bbb12cdbe  calib/12662211/states.json
d171ca8bfc40a3fd2e8323bf550c5c59c94dfcb7972e46914d9b4797435d0914  calib/12662211/paths/q62.json
HASHES
cd "$JOB"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv || true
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
  cp "$JOB"/*.json "$JOB"/gpu.csv "$JOB"/gpu_ext.csv "$JOB"/gpu_ext.err "$SAVE/" 2>/dev/null
  [[ -f $RUN/snapshots.jsonl ]] && gzip -c "$RUN/snapshots.jsonl" > "$SAVE/snapshots.jsonl.gz"
  tar -czf "$SAVE/paths.tar.gz" -C "$RUN" states.json scorer.sha256 paths 2>/dev/null
  [[ $rc -eq 0 && ${#FAILED[@]} -gt 0 ]] && rc=1
  echo "end=$(date -Is) phase=$phase failed=${FAILED[*]:-none} rc=$rc"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > gpu.csv &
monitors+=($!)
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu \
  --format=csv -l 2 > gpu_ext.csv 2> gpu_ext.err &
monitors+=($!)

run() {  # run <phase> <required 0|1> <timeout seconds> <deadline, Unix time or inf> [phase arguments]
  local name=$1 required=$2 limit=$3 deadline=$4 rc=0
  shift 4
  phase=$name
  echo "== $name start $(date -Is) timeout=${limit}s deadline=$deadline"
  timeout "$limit" env APPTAINERENV_DEADLINE="$deadline" apptainer exec --nv --cleanenv -B /scratch "$SIF" \
    "$EX/bin/python" -I -u "$JOB/prune_pilot.py" "$name" "$ROOT" "$RUN" "$JOB" "$@" || rc=$?
  cp "$JOB"/*.json "$SAVE/" 2>/dev/null || true
  echo "== $name end $(date -Is) rc=$rc"
  if [[ $rc -ne 0 ]]; then
    FAILED+=("$name")
    if [[ $required -eq 1 ]]; then exit "$rc"; fi
  fi
}

run freeze 1 900 inf
run check 0 900 inf
PRUNE_DEADLINE=$((END - 15 * 60))
run prune 1 $((PRUNE_DEADLINE - $(date +%s) + 300)) "$PRUNE_DEADLINE" "$SHARD"
run export 1 600 inf
