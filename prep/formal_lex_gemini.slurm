#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=/scratch/zha.j/efficient_reasoning
run=$root/formal_lex_gemini_v1
archive=$HOME/efficient_reasoning/manifests/formal_lex_gemini_v1
task=$1
mkdir -p "$run"/{train,eval,jobs} "$archive"
job=$run/jobs/$SLURM_JOB_ID
mkdir "$job"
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
  cp "$job/status.txt" "$archive/$task.status.txt"
  if [[ -s $job/gpu.csv ]]; then gzip -c "$job/gpu.csv" > "$archive/$task.gpu.csv.gz"; fi
  exit "$rc"
}
trap finish EXIT

echo "start=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION node=$(hostname -s) task=$task run=$run"
sha256sum --quiet -c bundle.sha256
cmp bundle.sha256 "$run/bundle.sha256"

sif=/scratch/zha.j/cs6120/containers/vllm.sif
ex=$root/envs/vllm-extras/bin/python
tr=$root/envs/axolotl-0.21.1/bin/python
cache=$root/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$cache/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$cache/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$cache/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_ER_ROOT=$root APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID

deadline=$((SLURM_JOB_END_TIME - 180))
export APPTAINERENV_DEADLINE=$deadline

step() {
  phase=$1
  shift
  local left=$((deadline - $(date +%s)))
  echo "== $phase $(date -Is) budget=$left"
  if ((left <= 0)); then echo "deadline before $phase"; exit 124; fi
  timeout --kill-after=30s "$left" "$@"
}

case "$task" in
  build)
    step tests apptainer exec --cleanenv -B /scratch "$sif" "$ex" -I -u "$PWD/test_formal_lex_gemini.py" -v
    step build-vllm apptainer exec --cleanenv -B /scratch "$sif" "$ex" -I -u "$PWD/formal_lex_gemini.py" build "$root" "$run"
    step verify-axolotl env APPTAINERENV_MSLK_PYTHON_ONLY=1 apptainer exec --cleanenv -B /scratch "$sif" "$tr" -I -u "$PWD/formal_lex_gemini.py" verify "$root" "$run"
    phase=hash-data
    (cd "$run" && sha256sum s{0,1,2}/data/conditions/*.jsonl s{0,1,2}/data/summary.json s{0,1,2}/data/plan.json build_audit.json > data.sha256)
    cp "$run"/{data.sha256,build_audit.json} "$archive/"
    ;;
  r70|r50)
    (cd "$run" && sha256sum --quiet -c data.sha256)
    pct=70
    if [[ $task == r50 ]]; then pct=50; fi
    arm=formal_lex_gemini_$pct
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
    fields=timestamp,uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active
    nvidia-smi --query-gpu="$fields" --format=csv
    nvidia-smi --query-gpu="$fields" --format=csv -l 5 > "$job/gpu.csv" &
    monitor=$!
    for seed in 0 1 2; do
      name=${arm}_n1024_s$seed
      phase=storage-$name
      dest=$run/train/$name
      mkdir -p "$dest" "$archive/$name"
      df -hT /tmp /dev/shm "$run"
      localbase=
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
        "$root" "$run/s$seed/data/conditions/$arm.jsonl" "$work/$name" --seed "$seed" --examples 1024
      metadata
      cmp "$run/s$seed/data/plan.json" "$dest/plan.json"
      [[ $(wc -l < "$dest/train_log.jsonl") == 183 ]]
      for epoch in 1 2 3 4 5; do
        tag=${name}_e$epoch
        step eval-$tag "${ax[@]}" "$ex" -I -u "$PWD/eval_student.py" generate "$root" \
          "$work/$name/ckpt_e$epoch" "$run/eval/$tag.jsonl"
        cp "$run/eval/$tag.summary.json" "$archive/$name/"
        gzip -c "$run/eval/$tag.jsonl" > "$archive/$name/$tag.jsonl.gz"
      done
      step persist-$name cp -R "$work/$name/ckpt_e5" "$dest/ckpt_e5.partial"
      mv -T "$dest/ckpt_e5.partial" "$dest/ckpt_e5"
      echo "Persisted $dest/ckpt_e5 $(date -Is)"
      cleanup
    done
    ;;
  compare)
    (cd "$run" && sha256sum --quiet -c data.sha256)
    step compare apptainer exec --cleanenv -B /scratch "$sif" "$ex" -I -u "$PWD/formal_lex_gemini.py" compare "$root" "$run"
    phase=archive
    (cd "$run/eval" && sha256sum *.jsonl *.summary.json > "$run/dev.sha256")
    cp "$run"/{dev.sha256,formal_lex_gemini_dev.json} "$archive/"
    ;;
  *)
    echo "unsupported task: $task" >&2
    exit 2
    ;;
esac
phase=done
