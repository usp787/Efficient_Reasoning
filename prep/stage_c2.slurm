#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
ROOT=/scratch/zha.j/efficient_reasoning
stage=$1
task=$2
first=$3
shift 3
[[ $stage == c2 || $stage == confirm ]]
if [[ $first == new ]]; then
  first=$SLURM_JOB_ID
  init=yes
else
  init=no
fi
[[ $first =~ ^[0-9]+$ ]]
RUN=$ROOT/stage_${stage}_$first
if [[ $init == yes ]]; then
  mkdir "$RUN"
  mkdir "$RUN"/{jobs,eval,train}
  cp core.sha256 "$RUN/"
fi
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/${stage}_$SLURM_JOB_ID
mkdir "$JOB" "$SAVE"
echo "start=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION task=$task node=$(hostname -s) run=$RUN"
phase=inputs
monitor=
trained=()
finish() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ -n $monitor ]]; then
    kill "$monitor" 2>/dev/null
    wait "$monitor" 2>/dev/null
  fi
  echo "end=$(date -Is) job=$SLURM_JOB_ID phase=$phase rc=$rc" | tee "$JOB/status.txt"
  cp core.sha256 "$JOB/status.txt" "$SAVE/"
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
  elif [[ $task == prepare && -s $RUN/states.json ]]; then
    gzip -c "$RUN/states.json" > "$SAVE/states.json.gz"
    cp "$RUN"/plan*.json "$SAVE/"
  elif [[ $task == build && -s $RUN/data.sha256 ]]; then
    (cd "$RUN" && tar -czf "$SAVE/conditions.tar.gz" data.sha256 "${datasets[@]}")
  elif [[ $task == compare && -s $RUN/stage_${stage}.json ]]; then
    tar -czf "$SAVE/dev.tar.gz" -C "$RUN" eval
    cp "$RUN/stage_${stage}.json" "$SAVE/"
  fi
  exit "$rc"
}
trap finish EXIT
sha256sum --quiet -c core.sha256
cmp core.sha256 "$RUN/core.sha256"
if [[ $init == yes ]]; then
  (cd "$ROOT" && bash "$SLURM_SUBMIT_DIR/check_c2_inputs.sh")
  if [[ $stage == c2 ]]; then
    cp "$ROOT/stage_c_12819251"/eval/*.{jsonl,summary.json} "$RUN/eval/"
    cp "$ROOT/stage_b3_12819248"/eval/math_random_70_n1024_s0_e[1-5].{jsonl,summary.json} "$RUN/eval/"
    (cd "$RUN/eval" && sha256sum *.jsonl *.summary.json > "$RUN/baselines.sha256")
  else
    (cd "$ROOT/teacher/qwen2.5-7b-instruct_train_n10_t0.7" && sha256sum -c "$SLURM_SUBMIT_DIR/teacher_c2.sha256")
  fi
else
  if [[ $stage == confirm ]]; then
    (cd "$RUN" && sha256sum --quiet -c states.sha256)
  else
    (cd "$RUN/eval" && sha256sum --quiet -c "$RUN/baselines.sha256")
  fi
  if [[ $task == fit* || $task == compare ]]; then
    (cd "$RUN" && sha256sum --quiet -c data.sha256)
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
  prune[0-7]|fit*)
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

script=$PWD/stage_${stage}.py
if [[ $init == yes ]]; then
  step tests "${ax[@]}" "$ex" -m unittest -v test_build_snapshots test_eval_student test_prune_greedy test_stage_c2
fi
case "$task" in
  prepare)
    infer prepare "$script" prepare "$ROOT" "$RUN"
    (cd "$RUN" && sha256sum states.json plan{1,2}.json > states.sha256)
    ;;
  prune[0-7])
    infer "$task" "$script" prune "$ROOT" "$RUN" "${task#prune}"
    (cd "$RUN/shard${task#prune}" && sha256sum *.json > paths.sha256)
    ;;
  build)
    datasets=(data)
    if [[ $stage == confirm ]]; then
      (cd "$ROOT" && bash "$SLURM_SUBMIT_DIR/check_c2_inputs.sh")
      for shard in "$RUN"/shard[0-7]; do (cd "$shard" && sha256sum --quiet -c paths.sha256); done
      datasets=(s1/data s2/data)
    fi
    trainenv build "$script" build "$ROOT" "$RUN"
    infer verify "$script" verify "$ROOT" "$RUN"
    (cd "$RUN" && for d in "${datasets[@]}"; do
       sha256sum "$d"/conditions/*.jsonl "$d"/selection.jsonl "$d"/summary.json
     done > data.sha256)
    ;;
  fit*)
    seed=0
    data=$RUN/data
    plan=$ROOT/sft_runs/scale_v1/train/full_n1024_s0/plan.json
    if [[ $stage == confirm ]]; then
      seed=${task#fit}
      data=$RUN/s$seed/data
      plan=$RUN/plan$seed.json
    fi
    (( $# > 0 ))
    for arm in "$@"; do
      name=${arm}_n1024_s$seed
      trained+=("$name")
      trainenv "train-$name" "$PWD/train_sft.py" "$ROOT" "$data/conditions/$arm.jsonl" "$RUN/train/$name" --seed "$seed" --examples 1024
      cmp "$plan" "$RUN/train/$name/plan.json"
      for e in 1 2 3 4 5; do
        evaluate "${name}_e$e" "$RUN/train/$name/ckpt_e$e"
      done
    done
    ;;
  compare)
    if [[ $stage == confirm ]]; then
      [[ $1 =~ ^[0-9]+$ ]]
      other=$ROOT/stage_c2_$1
      (cd "$other/eval" && sha256sum --quiet -c "$other/dev.sha256")
      cp "$other"/eval/{greedy,math_random}_{70,50}_n1024_s0_e[1-5].{jsonl,summary.json} "$RUN/eval/"
    fi
    infer compare "$script" compare "$ROOT" "$RUN"
    (cd "$RUN/eval" && sha256sum *.jsonl *.summary.json > "$RUN/dev.sha256")
    ;;
  *) exit 2 ;;
esac
phase=done
