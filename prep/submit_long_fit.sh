#!/bin/bash
# Continue the 1 January round once the pinned teacher snapshot has been verified.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mode=${1:---preview}
root=/scratch/zha.j/efficient_reasoning
run=$root/long_pilot_v1
arc=$HOME/efficient_reasoning/manifests/long_pilot_v1
screen=$HOME/efficient_reasoning/submit_20270101_lr_screen_967e9fef
if [[ $mode == --submit ]]; then
    sha256sum --quiet -c bundle.sha256
    (cd "$screen" && sha256sum --quiet -c bundle.sha256)
    (cd "$run" && sha256sum --quiet -c splits.sha256)
    cmp "$screen/bundle.sha256" "$run/screen.sha256"
    for f in long_pilot.py teacher_sample.py chat_format.py; do cmp "$screen/$f" "$f"; done
    cmp "$screen/submitted.tsv" "$arc/screen.tsv"
    test -s "$root/models/Qwen3-30B-A3B-Thinking-2507/MANIFEST.json"
    [[ ! -e submitted.tsv && ! -e $run/fit.sha256 && ! -e $arc/fit.tsv ]]
    for e in route:13195202 base_r1:13195203 base_q4:13195204 sample_r1:13195205 sample_q4:13195206; do
        awk -v task="${e%:*}" -v id="${e#*:}" '$1==task && $2==id {n++} END {exit n!=1}' "$screen/submitted.tsv"
    done
    # Refuse a continuation if any earlier job failed. Keep pending dependencies.
    for id in {13195199..13195206}; do
        info=$(scontrol show job -o "$id" 2>/dev/null || true)
        if [[ $info =~ JobState=(PENDING|RUNNING|COMPLETING|CONFIGURING) ]]; then
            continue
        fi
        grep -q 'phase=done rc=0' "$run/jobs/$id/status.txt"
    done
    (set -C; : > submitted.tsv; cat bundle.sha256 > "$run/fit.sha256")
    cp bundle.sha256 "$arc/fit.sha256"
elif [[ $mode != --preview ]]; then
    exit 2
fi

submit() {
    local task=$1 part=$2 wall=$3 mem=$4 dep=$5 stamp reply
    local args=(--parsable --no-requeue "--job-name=er_lr_$task" -p "$part" -t "$wall" "--mem=$mem")
    if [[ $part == gpu* ]]; then args+=(--gres=gpu:h200:1); fi
    if [[ -n $dep ]]; then args+=("--dependency=afterok:$dep" --kill-on-invalid-dep=yes); fi
    stamp=$(date -Is)
    echo "$stamp sbatch ${args[*]} long_pilot.slurm $task fit"
    job=preview_$task
    if [[ $mode == --submit ]]; then
        reply=$(sbatch "${args[@]}" long_pilot.slurm "$task" fit)
        job=${reply%%;*}
        [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected response $reply" >&2; exit 1; }
        printf '%s\t%s\t%s\t%s\n' "$task" "$job" "$part" "$stamp" | tee -a submitted.tsv
        cp submitted.tsv "$arc/fit.tsv"
    fi
}

# Only name active dependencies. Finished Slurm jobs can age out of scontrol.
active() {
    local dep= id
    for id in "$@"; do
        if [[ $mode == --submit && -s $run/jobs/$id/status.txt ]] && grep -q 'phase=done rc=0' "$run/jobs/$id/status.txt"; then
            continue
        fi
        dep=${dep:+$dep:}$id
    done
    echo "$dep"
}
submit teacher_check short 00:30:00 48G ""
preflight=$job
submit qualify_teacher gpu-short 01:50:00 160G "$(active 13195202 "$preflight")"
teacher=$job
submit compare short 00:20:00 24G "$(active "$teacher" 13195203 13195204)"
compare=$job
submit teacher_pool gpu-short 02:00:00 160G "$compare"
pool=$job
submit build short 02:00:00 64G "$(active "$pool" 13195205 13195206)"
build=$job
fits=
for role in r1 q4; do
    for treatment in full lex; do
        submit "fit_${role}_$treatment" gpu-short 02:00:00 128G "$build"
        fits=${fits:+$fits:}$job
    done
done
submit report short 00:30:00 32G "$fits"
