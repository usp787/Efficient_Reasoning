#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
# Resources and all afterok edges are set by submit_stage_b1.py. No submissions from a compute node.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
ROOT=/scratch/zha.j/efficient_reasoning
OLD=$ROOT/sft_runs/scale_v1
check=${1:?preflight job ID}
task=${2:?task name}
[[ $check =~ ^[0-9]+$ ]]
RUN=$ROOT/stage_b1_$check
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/b1_$SLURM_JOB_ID
echo "start=$(date -Is) job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION task=$task run=$RUN"
mkdir "$JOB" "$SAVE"
phase=inputs
monitor=
finish() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ -n $monitor ]]; then
    kill "$monitor" 2>/dev/null
    wait "$monitor" 2>/dev/null
  fi
  echo "end=$(date -Is) job=$SLURM_JOB_ID phase=$phase rc=$rc" | tee "$JOB/status.txt"
  cp "$JOB"/status.txt core.sha256 "$SAVE/"
  [[ ! -s $JOB/gpu.csv ]] || gzip -c "$JOB/gpu.csv" > "$SAVE/gpu.csv.gz"
  if [[ -n ${name:-} ]]; then
    d=$RUN/train/$name
    [[ -d $d ]] || d=$d.partial
    if [[ -d $d ]]; then
      cp "$d"/config.json "$d"/train_log.jsonl "$d"/train_summary.json "$SAVE/" 2>/dev/null
    fi
  fi
  if [[ $task == prune* && -d $RUN/shard${task#prune} ]]; then
    tar -czf "$SAVE/paths.tar.gz" -C "$RUN" "shard${task#prune}"
  fi
  if [[ $task == merge && -d $RUN/data ]]; then
    tar -czf "$SAVE/conditions.tar.gz" -C "$RUN" data states.json
  fi
  if [[ $task == finish || $task == compare ]]; then
    tar -czf "$SAVE/dev.tar.gz" -C "$RUN" eval
    cp "$RUN"/stage_*.json "$SAVE/" 2>/dev/null
  fi
  exit "$rc"
}
trap finish EXIT
sha256sum --quiet -c core.sha256
cmp core.sha256 "$RUN/core.sha256"
(cd "$ROOT" && sha256sum --quiet -c "$SLURM_SUBMIT_DIR/stage_b1_inputs.sha256")
(cd "$RUN" && sha256sum -c states.sha256)
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
ex=$ROOT/envs/vllm-extras/bin/python
tr=$ROOT/envs/axolotl-0.21.1/bin/python
CACHE=$ROOT/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$CACHE/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$CACHE/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$CACHE/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$CACHE/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_ER_ROOT=$ROOT APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID
ax=(apptainer exec --cleanenv -B /scratch)
case "$task" in
  merge|compare) ;;
  finish|prune[0-3]|greedy_70|random_70|surprisal_70)
    ax+=(--nv)
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
    fields=timestamp,uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active
    nvidia-smi --query-gpu="$fields" --format=csv
    nvidia-smi --query-gpu="$fields" --format=csv -l 5 > "$JOB/gpu.csv" &
    monitor=$!
    ;;
  *) echo "invalid task $task"; exit 2 ;;
esac
ax+=("$SIF")
# Use the allocation's actual time budget, not the old sequence-count timeout.
deadline=$((SLURM_JOB_END_TIME - 180))
export APPTAINERENV_DEADLINE=$deadline

step() {
  phase=$1
  shift
  local left=$((deadline - $(date +%s)))
  echo "== $phase $(date -Is) budget=$left"
  if ((left <= 0)); then echo "deadline before $phase"; exit 124; fi
  timeout --kill-after=30s "$((left + 30))" "$@"
}
infer() {
  local tag=$1
  shift
  step "$tag" "${ax[@]}" "$ex" -I -u "$@"
}
trainenv() {
  local tag=$1
  shift
  step "$tag" env APPTAINERENV_MSLK_PYTHON_ONLY=1 "${ax[@]}" "$tr" -I -u "$@"
}
evaluate() {
  infer "eval-$1" "$PWD/eval_student.py" generate "$ROOT" "$2" "$RUN/eval/$1.jsonl"
}
fit() {
  name=${1}_n1024_s0
  trainenv "train-$name" "$PWD/train_sft.py" "$ROOT" "$2" "$RUN/train/$name" --seed 0 --examples 1024
  cmp "$OLD/train/full_n1024_s0/plan.json" "$RUN/train/$name/plan.json"
  for e in 1 2 3 4 5; do
    evaluate "${name}_e$e" "$RUN/train/$name/ckpt_e$e"
  done
}

case "$task" in
  finish)
    for e in 1 2 3 4; do
      evaluate "full_n6659_s0_e$e" "$RUN/old6659/ckpt_e$e"
    done
    fit answer "$ROOT/sft_data/scale_v1/conditions/answer_n1024.jsonl"
    infer gate "$PWD/stage_b1_compare.py" "$RUN" stage_a
    ;;
  prune[0-3])
    infer "$task" "$PWD/stage_b1.py" prune "$ROOT" "$RUN" "${task#prune}"
    ;;
  merge)
    trainenv build "$PWD/stage_b1.py" merge "$ROOT" "$RUN"
    infer verify "$PWD/stage_b1.py" merge "$ROOT" "$RUN"
    (cd "$RUN/data" && sha256sum conditions/*.jsonl selection.jsonl summary.json > "$RUN/data.sha256")
    ;;
  greedy_70|random_70|surprisal_70)
    (cd "$RUN/data" && sha256sum -c "$RUN/data.sha256")
    fit "$task" "$RUN/data/conditions/$task.jsonl"
    ;;
  compare)
    infer compare "$PWD/stage_b1_compare.py" "$RUN" stage_b1
    ;;
esac
phase=done
