#!/bin/bash
# From prep, use --bundle NEW_DIR. On Explorer, run the bundled copy with --submit.
# The default is a local dry run. Never resume an interrupted submission automatically.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ ${1:-} == --bundle ]]; then
    dst=$2
    mkdir "$dst"
    cp gsm8k_final.py test_gsm8k_final.py gsm8k_final.slurm gsm8k_final_inputs.sha256 \
       submit_gsm8k_final.sh eval_student.py chat_format.py teacher_sample.py check_data.py \
       test_eval_student.py train_sft.py test_train_sft.py ../reproduction_plan.md "$dst/"
    (cd "$dst" && sha256sum *.py *.sh *.slurm *.md gsm8k_final_inputs.sha256 > bundle.sha256)
    exit
fi
mode=${1:---preview}
root=/scratch/zha.j/efficient_reasoning
run=$root/gsm8k_test_v1
archive=$HOME/efficient_reasoning/manifests/gsm8k_test_v1
if [[ $mode == --submit ]]; then
    sha256sum --quiet -c bundle.sha256
    (cd "$root" && sha256sum --quiet -c "$OLDPWD/gsm8k_final_inputs.sha256")
    [[ -d $root/logs && ! -e $run && ! -e $archive && ! -e submitted.tsv ]]
    mkdir "$run" "$archive"
    mkdir "$run/jobs" "$run/eval" "$archive/eval"
    cp bundle.sha256 "$run/"
    cp bundle.sha256 reproduction_plan.md gsm8k_final_inputs.sha256 "$archive/"
    (set -C; : > submitted.tsv)
elif [[ $mode != --preview ]]; then
    echo "Expected --bundle NEW_DIR, --preview or --submit" >&2
    exit 2
fi

submit() {
    local task=$1 part=$2 wall=$3 reply stamp
    shift 3
    local args=(--parsable --no-requeue "--job-name=er_test_$task" -p "$part" -t "$wall" "$@" gsm8k_final.slurm "$task")
    stamp=$(date -Is)
    echo "$stamp sbatch ${args[*]}"
    if [[ $mode == --submit ]]; then
        reply=$(sbatch "${args[@]}")
        job=${reply%%;*}
        if [[ ! $job =~ ^[0-9]+$ ]]; then echo "Invalid sbatch response: $reply"; exit 1; fi
        printf '%s\t%s\t%s\t%s\n' "$task" "$job" "$part" "$stamp" | tee -a submitted.tsv
    else
        job=preview_$task
    fi
}
submit check short 00:30:00 --mem=32G
check=$job
gpu=(--mem=96G --gres=gpu:h200:1 --exclude=d4053 "--dependency=afterok:$check" --kill-on-invalid-dep=yes)
submit r70 gpu-short 02:00:00 "${gpu[@]}"
r70=$job
submit r50 gpu-short 02:00:00 "${gpu[@]}"
r50=$job
submit compare short 00:30:00 --mem=24G "--dependency=afterok:$r70:$r50" --kill-on-invalid-dep=yes
if [[ $mode == --submit ]]; then cp submitted.tsv "$archive/"; fi
