#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=/scratch/zha.j/efficient_reasoning
task=$1
run=$root/formal_lex_independent_v1
job=$run/jobs/$SLURM_JOB_ID
archive=$HOME/efficient_reasoning/manifests/formal_lex_independent_v1/$SLURM_JOB_ID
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
sha256sum --quiet -c bundle.sha256
cmp bundle.sha256 "$run/bundle.sha256"
(cd "$root" && sha256sum --quiet -c "$SLURM_SUBMIT_DIR/lex_inputs.sha256")
if [[ $task != build ]]; then
  (cd "$run" && sha256sum --quiet -c data.sha256)
fi
if [[ $task == build || $task == compare ]]; then
  (cd "$root/formal_lex_gemini_v1" && sha256sum --quiet -c data.sha256)
  (cd "$root/math_guard_v1" && sha256sum --quiet -c dev.sha256)
  (cd "$root/stage_confirm_recovery_13037498/eval" && sha256sum --quiet -c ../dev.sha256)
fi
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

ax=(apptainer exec --cleanenv -B /scratch)
if [[ $task == build ]]; then
  export APPTAINERENV_TOKENIZERS_PARALLELISM=true APPTAINERENV_RAYON_NUM_THREADS=6
  step tests "${ax[@]}" "$sif" "$ex" -m unittest -v test_formal_lex_gemini test_formal_lex test_eval_student
  step build env APPTAINERENV_MSLK_PYTHON_ONLY=1 "${ax[@]}" "$sif" "$tr" -I -u "$PWD/formal_lex.py" build "$root" "$run"
  step verify "${ax[@]}" "$sif" "$ex" -I -u "$PWD/formal_lex.py" verify "$root" "$run"
  step audit "${ax[@]}" "$sif" "$ex" -I -u "$PWD/formal_lex.py" audit "$root" "$run"
  phase=plans
  cmp "$run/data/plan0.json" "$root/sft_runs/scale_v1/train/full_n1024_s0/plan.json"
  for seed in 1 2; do cmp "$run/data/plan$seed.json" "$root/stage_confirm_12919122/plan$seed.json"; done
  (cd "$run" && sha256sum data/* changes.json build_seconds.json verify_seconds.json > data.sha256)
  tar -czf "$archive/data.tar.gz" -C "$run" data data.sha256 changes.json build_seconds.json verify_seconds.json
elif [[ $task == compare ]]; then
  (cd "$run" && for p in 50 70; do
    for s in 0 1 2; do sha256sum --quiet -c "train/formal_lex_${p}_n1024_s$s/eval.sha256"; done
  done)
  step compare "${ax[@]}" "$sif" "$ex" -I -u "$PWD/formal_lex.py" compare "$root" "$run"
  phase=archive
  (cd "$run" && sha256sum eval/* formal_lex_dev.json > dev.sha256)
  tar -czf "$archive/dev.tar.gz" -C "$run" eval dev.sha256
  cp "$run/formal_lex_dev.json" "$archive/"
else
  [[ $task =~ ^fit(50|70)_([012])$ ]]
  pct=${BASH_REMATCH[1]}
  seed=${BASH_REMATCH[2]}
  if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
  fields=timestamp,uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active
  nvidia-smi --query-gpu="$fields" --format=csv
  nvidia-smi --query-gpu="$fields" --format=csv -l 5 > "$job/gpu.csv" &
  monitor=$!
  name=formal_lex_${pct}_n1024_s$seed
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
    "$root" "$run/data/$name.jsonl" "$work/$name" --seed "$seed" --examples 1024
  metadata
  cmp "$run/data/plan$seed.json" "$dest/plan.json"
  [[ $(wc -l < "$dest/train_log.jsonl") == 183 ]]
  # Publish only the final weights. Until the copy succeeds, the directory is marked partial.
  step persist-$name cp -R "$work/$name/ckpt_e5" "$dest/ckpt_e5.partial"
  mv -T "$dest/ckpt_e5.partial" "$dest/ckpt_e5"
  echo "Persisted $dest/ckpt_e5 $(date -Is)"
  for epoch in 1 2 3 4 5; do
    tag=${name}_e$epoch
    step eval-$tag "${ax[@]}" "$ex" -I -u "$PWD/eval_student.py" generate "$root" \
      "$work/$name/ckpt_e$epoch" "$run/eval/$tag.jsonl"
    cp "$run/eval/$tag".{jsonl,summary.json} "$archive/$name/"
  done
  phase=hash-$name
  (cd "$run" && sha256sum eval/"$name"_e*.jsonl eval/"$name"_e*.summary.json > "$dest/eval.sha256")
  cp "$dest/eval.sha256" "$archive/$name/"
  cleanup
fi
phase=done
