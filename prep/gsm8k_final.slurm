#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=/scratch/zha.j/efficient_reasoning
run=$root/gsm8k_test_v1
archive=$HOME/efficient_reasoning/manifests/gsm8k_test_v1
task=$1
job=$run/jobs/$SLURM_JOB_ID
mkdir "$job"
phase=verify
finish() {
    rc=$?
    trap - EXIT
    set +e
    echo "end=$(date -Is) job=$SLURM_JOB_ID phase=$phase rc=$rc" | tee "$job/status.txt"
    cp "$job/status.txt" "$archive/$task.status.txt"
    exit "$rc"
}
trap finish EXIT
echo "start=$(date -Is) job=$SLURM_JOB_ID task=$task partition=$SLURM_JOB_PARTITION node=$(hostname -s)"
sha256sum --quiet -c bundle.sha256
cmp bundle.sha256 "$run/bundle.sha256"
(cd "$root" && sha256sum --quiet -c "$SLURM_SUBMIT_DIR/gsm8k_final_inputs.sha256")
cache=$root/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$cache/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$cache/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$cache/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID APPTAINERENV_ER_ROOT=$root
ax=(apptainer exec --cleanenv -B /scratch)
if [[ $task == r70 || $task == r50 ]]; then
    ax+=(--nv)
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
    nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
fi
ax+=(/scratch/zha.j/cs6120/containers/vllm.sif "$root/envs/vllm-extras/bin/python")
step() {
    phase=$1
    shift
    local limit=$((SLURM_JOB_END_TIME - $(date +%s) - 90))
    echo "== $phase $(date -Is) budget=$limit" >&2
    if ((limit<=0)); then echo "deadline before $phase"; exit 124; fi
    timeout --kill-after=30s "$limit" "${ax[@]}" "$@"
}
script=$PWD/gsm8k_final.py
if [[ $task != check ]]; then
    (cd "$run" && sha256sum --quiet -c inputs.sha256)
fi
case "$task" in
    check)
        step tests -m unittest -v test_gsm8k_final test_eval_student
        step splits -I -u "$PWD/check_data.py" "$root"
        step inventory -I -u "$script" check "$root" "$run"
        (cd "$run" && sha256sum inputs.json > inputs.sha256)
        cp "$run"/inputs.{json,sha256} "$archive/"
        ;;
    r70|r50)
        step list -I "$script" list "$root" "$run" "$task" > "$job/models.txt"
        expected=8
        if [[ $task == r50 ]]; then expected=9; fi
        [[ $(wc -l < "$job/models.txt") == "$expected" ]]
        mapfile -t labels < "$job/models.txt"
        for name in "${labels[@]}"; do
            step "eval-$name" -I -u "$script" generate "$root" "$run" "$name"
            phase=save-$name
            cp "$run/eval/$name.summary.json" "$archive/eval/"
            gzip -c "$run/eval/$name.jsonl" > "$archive/eval/$name.jsonl.gz"
            echo "$name" >> "$job/completed.txt"
        done
        ;;
    compare)
        step compare -I -u "$script" compare "$root" "$run"
        phase=archive
        (cd "$run" && sha256sum eval/*.jsonl eval/*.summary.json gsm8k_test.json > predictions.sha256)
        cp "$run"/{gsm8k_test.json,predictions.sha256} "$archive/"
        (cd "$archive" && sha256sum eval/* > archive.sha256)
        ;;
    *) echo "unsupported job"; exit 2 ;;
esac
phase=done
