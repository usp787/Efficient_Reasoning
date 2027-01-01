#!/bin/bash
# One-shot, fail-fast Slurm DAG. The teacher and fitting stages use a separate bundle.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mode=${1:---preview}
root=/scratch/zha.j/efficient_reasoning
run=$root/long_pilot_v1
arc=$HOME/efficient_reasoning/manifests/long_pilot_v1
if [[ $mode == --submit ]]; then
    sha256sum --quiet -c bundle.sha256
    [[ -d $root/logs && ! -e submitted.tsv && ! -e "$run" && ! -e "$arc" ]]
    mkdir "$run" "$arc" "$run/jobs" "$run/weights"
    cp bundle.sha256 "$run/screen.sha256"
    cp bundle.sha256 "$arc/screen.sha256"
    (set -C; : > submitted.tsv)
elif [[ $mode != --preview ]]; then
    exit 2
fi

submit() {
    local task=$1 part=$2 wall=$3 mem=$4 dep=$5 stamp reply
    local args=(--parsable --no-requeue "--job-name=er_lr_$task" -p "$part" -t "$wall" "--mem=$mem")
    if [[ $part == gpu* ]]; then args+=(--gres=gpu:h200:1); fi
    if [[ -n $dep ]]; then args+=("--dependency=afterok:$dep" --kill-on-invalid-dep=yes); fi
    stamp=$(date -Is)
    echo "$stamp sbatch ${args[*]} long_pilot.slurm $task screen"
    job=preview_$task
    if [[ $mode == --submit ]]; then
        reply=$(sbatch "${args[@]}" long_pilot.slurm "$task" screen)
        job=${reply%%;*}
        [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected response $reply" >&2; exit 1; }
        printf '%s\t%s\t%s\t%s\n' "$task" "$job" "$part" "$stamp" | tee -a submitted.tsv
        cp submitted.tsv "$arc/screen.tsv"
    fi
}

submit prepare short 00:30:00 32G ""
prep=$job
submit screen_r1 gpu-short 00:50:00 96G "$prep"
r1=$job
submit screen_q4 gpu-short 00:50:00 96G "$prep"
q4=$job
submit route short 00:15:00 16G "$r1:$q4"
route=$job
submit base_r1 gpu-short 01:45:00 112G "$route"
br=$job
submit base_q4 gpu-short 01:45:00 112G "$route"
bq=$job
submit sample_r1 gpu-short 01:45:00 112G "$br:$bq"
submit sample_q4 gpu-short 01:45:00 112G "$br:$bq"
