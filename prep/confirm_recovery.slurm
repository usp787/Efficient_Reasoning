#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=/scratch/zha.j/efficient_reasoning
old=$root/stage_confirm_12919122
zero=$root/stage_c2_12919117
task=$1
[[ $2 == 13037498 ]]
run=$root/stage_confirm_recovery_$2
mkdir -p "$run"/{train,eval,jobs}
job=$run/jobs/$SLURM_JOB_ID
archive=$HOME/efficient_reasoning/manifests/cr_$SLURM_JOB_ID
mkdir "$job" "$archive"
phase=verify
monitor=
work=
name=
localbase=
metadata() {
  local d=$work/$name
  [[ -d $d ]] || d=$d.partial
  [[ -d $d ]] || return 0
  for f in config.json plan.json train_log.jsonl train_summary.json; do
    if [[ -f $d/$f ]]; then
      cp "$d/$f" "$run/train/$name/"
      cp "$d/$f" "$archive/$name/"
    fi
  done
}
cleanup() {
  # Only unlink this student's private, newly created staging area.
  if [[ -n $work && ( $localbase == /tmp || $localbase == /dev/shm ) &&
        $work == "$localbase/er-$SLURM_JOB_ID-"???????? && -O $work && ! -L $work ]]; then
    rm -rf -- "$work"
    work=
  fi
}
finish() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null; wait "$monitor" 2>/dev/null; fi
  echo "end=$(date -Is) job=$SLURM_JOB_ID phase=$phase rc=$rc" | tee "$job/status.txt"
  if [[ -n $work && -n $name ]]; then metadata; cleanup; fi
  cp "$job/status.txt" "$archive/"
  if [[ -s $job/gpu.csv ]]; then gzip -c "$job/gpu.csv" > "$archive/gpu.csv.gz"; fi
  exit "$rc"
}
trap finish EXIT
echo "start=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION node=$(hostname -s) task=$task run=$run"
sha256sum --quiet -c recovery.sha256
sha256sum --quiet -c core.sha256
cmp core.sha256 "$old/core.sha256"
cmp core.sha256 "$zero/core.sha256"
cp core.sha256 recovery.sha256 "$archive/"
(
  cd "$old"
  echo 'effe062a70a16cc6ab3f410c21c5fd9baac70b2b64f018c298726ef4e5997dc2  states.sha256' | sha256sum -c -
  echo '9b1ebd968db6d4ece8402cb5fde63539ef3474e746d333289a051571a3cccb79  data.sha256' | sha256sum -c -
  sha256sum --quiet -c states.sha256
  sha256sum --quiet -c data.sha256
)
sif=/scratch/zha.j/cs6120/containers/vllm.sif
ex=$root/envs/vllm-extras/bin/python
tr=$root/envs/axolotl-0.21.1/bin/python
cache=$root/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$cache/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$cache/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$cache/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_ER_ROOT=$root APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID
deadline=$((SLURM_JOB_END_TIME-180))
export APPTAINERENV_DEADLINE=$deadline
step() {
  phase=$1
  shift
  local left=$((deadline - $(date +%s)))
  echo "== $phase $(date -Is) budget=$left"
  if ((left<=0)); then echo "deadline before $phase"; exit 124; fi
  timeout --kill-after=30s "$left" "$@"
}

if [[ $task == compare ]]; then
  phase=collect
  (cd "$zero" && echo '85ad9f5b45acc6ae360b064255e2581f59534ad5ae508e9827fd6ac8bda171a1  dev.sha256' | sha256sum -c -)
  (cd "$zero/eval" && sha256sum --quiet -c ../dev.sha256)
  cp "$zero"/eval/{greedy,math_random}_{70,50}_n1024_s0_e[1-5].{jsonl,summary.json} "$run/eval/"
  for seed in 1 2; do
    prior=greedy_70_n1024_s$seed
    for f in "$old"/eval/"$prior"_e[1-5].{jsonl,summary.json}; do
      cmp "$f" "$HOME/efficient_reasoning/manifests/confirm_$((12919131+seed))/$prior/${f##*/}"
      cp "$f" "$run/eval/"
    done
  done
  step compare apptainer exec --cleanenv -B /scratch "$sif" "$ex" -I -u "$PWD/stage_confirm.py" compare "$root" "$run"
  (cd "$run/eval" && sha256sum *.jsonl *.summary.json > "$run/dev.sha256")
  tar -czf "$archive/dev.tar.gz" -C "$run" eval
  cp "$run"/{dev.sha256,stage_confirm.json} "$archive/"
else
  [[ $task == math_random_70 || $task == greedy_50 || $task == math_random_50 ]]
  if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
  fields=timestamp,uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active
  nvidia-smi --query-gpu="$fields" --format=csv
  nvidia-smi --query-gpu="$fields" --format=csv -l 5 > "$job/gpu.csv" &
  monitor=$!
  for seed in 1 2; do
    name=${task}_n1024_s$seed
    phase=storage-$name
    dest=$run/train/$name
    mkdir "$dest" "$archive/$name"
    df -hT /tmp /dev/shm "$run"
    localbase=
    # Pick node-local storage before training. Five BF16 snapshots need ~68 GiB.
    for candidate in /tmp /dev/shm; do
      case $(stat -f -c %T "$candidate") in xfs|ext2/ext3|tmpfs|btrfs) ;; *) continue ;; esac
      if [[ -w $candidate ]] && (( $(df -B1 --output=avail "$candidate" | tail -1) >= 96*1024**3 )); then
        localbase=$candidate
        break
      fi
    done
    [[ -n $localbase ]] || { echo "Insufficient local checkpoint space for $name"; exit 1; }
    work=$(mktemp -d "$localbase/er-$SLURM_JOB_ID-XXXXXXXX")
    echo "Ephemeral staging $work"
    ax=(apptainer exec --cleanenv --nv -B /scratch -B "$work" "$sif")
    step train-$name env APPTAINERENV_MSLK_PYTHON_ONLY=1 "${ax[@]}" "$tr" -I -u "$PWD/train_sft.py" \
      "$root" "$old/s$seed/data/conditions/$task.jsonl" "$work/$name" --seed "$seed" --examples 1024
    metadata
    cmp "$old/plan$seed.json" "$dest/plan.json"
    [[ $(wc -l < "$dest/train_log.jsonl") == 183 ]]
    for epoch in 1 2 3 4 5; do
      tag=${name}_e$epoch
      step eval-$tag "${ax[@]}" "$ex" -I -u "$PWD/eval_student.py" generate "$root" \
        "$work/$name/ckpt_e$epoch" "$run/eval/$tag.jsonl"
      cp "$run/eval/$tag".{jsonl,summary.json} "$archive/$name/"
    done
    # Publish only the final weights. Until the copy succeeds, the directory is marked partial.
    step persist-$name cp -R "$work/$name/ckpt_e5" "$dest/ckpt_e5.partial"
    mv -T "$dest/ckpt_e5.partial" "$dest/ckpt_e5"
    echo "Persisted $dest/ckpt_e5 $(date -Is)"
    cleanup
  done
fi
phase=done
