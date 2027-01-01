#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=/scratch/zha.j/efficient_reasoning
run=$root/long_pilot_v1
task=$1
job=$run/jobs/$SLURM_JOB_ID
archive=$HOME/efficient_reasoning/manifests/long_pilot_v1/$SLURM_JOB_ID
mkdir "$job" "$archive"
phase=verify
monitor=
start=$(date -Is)
node=$(hostname -s)
finish() {
    local rc=$?
    trap - EXIT
    set +e
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null
        wait "$monitor" 2>/dev/null
        awk -F, 'NR>1 {if ($4+0>=90 && $5+0>0 && $5+0<=450) {bad++; if (bad>longest) longest=bad} else bad=0}
          END {print "longest_busy_low_clock_samples=" longest+0, "severe=" (longest>=12 ? "yes" : "no")}' "$job/gpu.csv" | tee "$job/clocks.txt"
        gzip -c "$job/gpu.csv" > "$archive/gpu.csv.gz"
        cp "$job/clocks.txt" "$archive/"
    fi
    echo "task=$task start=$start end=$(date -Is) job=$SLURM_JOB_ID node=$node partition=$SLURM_JOB_PARTITION phase=$phase rc=$rc" | tee "$job/status.txt"
    cp "$job/status.txt" "$archive/"
    exit "$rc"
}
trap finish EXIT
echo "start=$start job=$SLURM_JOB_ID task=$task node=$node partition=$SLURM_JOB_PARTITION"
sha256sum --quiet -c bundle.sha256
cmp bundle.sha256 "$run/${2:-screen}.sha256"
sif=/scratch/zha.j/cs6120/containers/vllm.sif
ex=$root/envs/vllm-extras/bin/python
tr=$root/envs/axolotl-0.21.1/bin/python
cache=$root/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
 APPTAINERENV_HF_HOME=$cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$cache/vllm \
 APPTAINERENV_TRITON_CACHE_DIR=$cache/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
 APPTAINERENV_XDG_CACHE_HOME=$cache/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
 APPTAINERENV_MSLK_PYTHON_ONLY=1 APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID
ax=(apptainer exec --cleanenv -B /scratch)
if [[ $SLURM_JOB_PARTITION == gpu* ]]; then
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
    fields=timestamp,uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_throttle_reasons.active
    nvidia-smi --query-gpu="$fields" --format=csv
    nvidia-smi --query-gpu="$fields" --format=csv -l 5 > "$job/gpu.csv" &
    monitor=$!
    ax+=(--nv)
fi
step() {
    phase=$1
    shift
    local left=$((SLURM_JOB_END_TIME - 150 - $(date +%s)))
    echo "phase=$phase $(date -Is) remaining=$left"
    ((left>0)) || exit 124
    timeout --kill-after=30s "$left" "${ax[@]}" "$sif" "$@"
}
case "$task" in
    prepare)
        step tests "$ex" -I -u "$PWD/test_long_pilot.py"
        step prepare "$ex" -I -u "$PWD/long_pilot.py" prepare
        (cd "$run" && sha256sum questions.json inputs.json > splits.sha256)
        cp "$run"/{splits.sha256,inputs.json} "$archive/"
        ;;
    teacher_check)
        (cd "$run" && sha256sum --quiet -c splits.sha256)
        step verify-teacher "$ex" -I -u "$PWD/long_pilot.py" teacher_check
        step test-targets "$ex" -I -u "$PWD/test_long_targets.py" TargetTest
        step test-merge "$tr" -I -u "$PWD/test_long_targets.py" TrainTest
        ;;
    build)
        (cd "$run" && sha256sum --quiet -c splits.sha256)
        step build "$ex" -I -u "$PWD/long_targets.py" build
        (cd "$run" && sha256sum *_design.json qualification.json route.json > designs.sha256)
        cp "$run"/{designs.sha256,*_design.json,*_audit.json} "$archive/"
        ;;
    fit_*)
        (cd "$run" && sha256sum --quiet -c splits.sha256 && sha256sum --quiet -c designs.sha256)
        IFS=_ read -r _ role treatment <<< "$task"
        [[ $role =~ ^(r1|q4)$ && $treatment =~ ^(full|lex)$ ]]
        active=$(python3 -I -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["active"]))' "$run/${role}_design.json")
        for source in s t; do
            arm=$source$treatment
            tag=${role}_$arm
            if [[ " $active " != *" $arm "* ]]; then
                echo "No eligible $tag fit"
                continue
            fi
            step "fit-$tag" "$tr" -I -u "$PWD/long_train.py" "$role" "$arm"
            cp "$run"/"$tag"_{updates.jsonl,adapter.safetensors,fit.summary.json} "$archive/"
            step "eval-$tag" "$ex" -I -u "$PWD/long_pilot.py" "eval_$role" "$arm"
            gzip -c "$run"/"$tag"_dev_0.json > "$archive"/"$tag"_dev_0.json.gz
        done
        ;;
    report)
        (cd "$run" && sha256sum --quiet -c splits.sha256 && sha256sum --quiet -c designs.sha256)
        step report "$ex" -I -u "$PWD/long_targets.py" report
        (cd "$run" && shopt -s nullglob && sha256sum *.json *.jsonl > results.sha256)
        cp "$run"/{long_dev.json,results.sha256} "$archive/"
        ;;
    *)
        (cd "$run" && sha256sum --quiet -c splits.sha256)
        step "$task" "$ex" -I -u "$PWD/long_pilot.py" "$task"
        ;;
esac
phase=archive
for f in "$run"/*.summary.json "$run"/{route,qualification,no_teacher}.json; do
    if [[ -f $f ]]; then cp "$f" "$archive/"; fi
done
phase=done
