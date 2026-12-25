#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
# Resources and all afterok edges are set by submit_stage_b3_c.py. No submissions from a compute node.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
ROOT=/scratch/zha.j/efficient_reasoning
OLD=$ROOT/sft_runs/scale_v1
SRC=$ROOT/stage_b2_12769593
stage=${1:?stage}
task=${2:?task}
shift 2
[[ $stage == b3 || $stage == c ]]
if [[ $stage:$task == b3:build || $stage:$task == c:prepare ]]; then
  check=$SLURM_JOB_ID
  first=yes
else
  check=${1:?first job ID}
  shift
  first=no
fi
[[ $check =~ ^[0-9]+$ ]]
RUN=$ROOT/stage_${stage}_$check
if [[ $first == yes ]]; then
  mkdir "$RUN"
  mkdir "$RUN"/{jobs,train,eval}
  cp core.sha256 "$RUN/"
fi
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/${stage}_$SLURM_JOB_ID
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
  for name in "${trained[@]}"; do
    d=$RUN/train/$name
    [[ -d $d ]] || d=$d.partial
    if [[ -d $d ]]; then
      mkdir "$SAVE/$name"
      cp "$d"/{config.json,train_log.jsonl,train_summary.json,plan.json} "$SAVE/$name/" 2>/dev/null
      cp "$RUN/eval/$name"_e* "$SAVE/$name/" 2>/dev/null
    fi
  done
  if [[ $task == prune* && -d $RUN/shard${task#prune} ]]; then
    tar -czf "$SAVE/paths.tar.gz" -C "$RUN" "shard${task#prune}"
  elif [[ $task == prepare && -s $RUN/shards.json ]]; then
    cp "$RUN/shards.json" "$SAVE/"
  elif [[ $task == build && -d $RUN/data ]]; then
    tar -czf "$SAVE/conditions.tar.gz" -C "$RUN" data data.sha256
  elif [[ $task == compare ]]; then
    tar -czf "$SAVE/dev.tar.gz" -C "$RUN" eval
    cp "$RUN/stage_${stage}.json" "$SAVE/"
  fi
  exit "$rc"
}
trained=()
trap finish EXIT
sha256sum --quiet -c core.sha256
cmp core.sha256 "$RUN/core.sha256"
if [[ $first == yes ]]; then
  (cd "$ROOT" && bash "$SLURM_SUBMIT_DIR/check_b3_c_inputs.sh")
  cp "$SRC"/eval/*.{jsonl,summary.json} "$RUN/eval/"
  (cd "$RUN/eval" && sha256sum *.jsonl *.summary.json > "$RUN/baselines.sha256")
else
  (cd "$RUN/eval" && sha256sum --quiet -c "$RUN/baselines.sha256")
  if [[ $stage == c ]]; then
    (cd "$RUN" && sha256sum --quiet -c shards.sha256)
  fi
  if [[ $task == fit* || $task == compare ]]; then
    (cd "$RUN/data" && sha256sum --quiet -c "$RUN/data.sha256")
  fi
fi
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
  build|compare|prepare) ;;
  prune[0-3]|fit*)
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
  local name=${1}_n1024_s0
  trained+=("$name")
  trainenv "train-$name" "$PWD/train_sft.py" "$ROOT" "$2" "$RUN/train/$name" --seed 0 --examples 1024
  cmp "$OLD/train/full_n1024_s0/plan.json" "$RUN/train/$name/plan.json"
  for e in 1 2 3 4 5; do
    evaluate "${name}_e$e" "$RUN/train/$name/ckpt_e$e"
  done
}

if [[ $first == yes ]]; then
  step tests "${ax[@]}" "$ex" -m unittest -v test_build_snapshots test_eval_student test_prune_greedy test_stage_b3_c
fi
case "$task" in
  prepare)
    infer prepare "$PWD/stage_b3_c.py" "$stage" prepare "$ROOT" "$RUN"
    (cd "$RUN" && sha256sum shards.json > shards.sha256)
    ;;
  prune[0-3])
    infer "$task" "$PWD/stage_b3_c.py" "$stage" prune "$ROOT" "$RUN" "${task#prune}"
    (cd "$RUN/shard${task#prune}" && sha256sum *.json > paths.sha256)
    ;;
  build)
    if [[ $stage == c ]]; then
      for shard in "$RUN"/shard[0-3]; do (cd "$shard" && sha256sum --quiet -c paths.sha256); done
    fi
    trainenv build "$PWD/stage_b3_c.py" "$stage" build "$ROOT" "$RUN"
    infer verify "$PWD/stage_b3_c.py" "$stage" verify "$ROOT" "$RUN"
    (cd "$RUN/data" && sha256sum conditions/*.jsonl selection.jsonl summary.json > "$RUN/data.sha256")
    ;;
  compare)
    infer compare "$PWD/stage_b3_c.py" "$stage" compare "$ROOT" "$RUN"
    ;;
  *)
    (( $# > 0 ))
    for arm in "$@"; do
      fit "$arm" "$RUN/data/conditions/$arm.jsonl"
    done
    ;;
esac
phase=done
