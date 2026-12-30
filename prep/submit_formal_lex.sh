#!/bin/bash
# Preview by default. Submit once on Explorer from an immutable bundle.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mode=${1:---preview}
if [[ $mode == --bundle ]]; then
    dest=$2
    mkdir "$dest"
    cp stage_guard.py formal_lex.slurm submit_formal_lex.sh lex_inputs.sha256 math_guard.py \
       formal_lex.py formal_lex_gemini.py test_formal_lex.py test_formal_lex_gemini.py stage_confirm.py stage_c2.py stage_mask.py \
       stage_b3_c.py stage_b2.py stage_b1.py stage_b1_compare.py build_snapshots.py bench_prune.py \
       train_sft.py eval_student.py test_eval_student.py test_train_sft.py teacher_sample.py chat_format.py \
       ../reproduction_plan.md bench_torch.py prune_calib.py prune_greedy.py prune_pilot.py prune_parity_vllm.py "$dest/"
    (cd "$dest" && sha256sum *.py *.slurm *.sh *.md lex_inputs.sha256 > bundle.sha256)
    exit
fi
root=/scratch/zha.j/efficient_reasoning
run=$root/formal_lex_independent_v1
archive=$HOME/efficient_reasoning/manifests/formal_lex_independent_v1
if [[ $mode == --submit ]]; then
    sha256sum --quiet -c bundle.sha256
    (cd "$root" && sha256sum --quiet -c "$OLDPWD/lex_inputs.sha256")
    [[ -d $root/logs && ! -e $run && ! -e $archive && ! -e submitted.tsv ]]
    mkdir "$run" "$archive"
    mkdir "$run"/{jobs,eval,train}
    cp bundle.sha256 "$run/"
    cp bundle.sha256 lex_inputs.sha256 reproduction_plan.md "$archive/"
    (set -C; : > submitted.tsv)
elif [[ $mode != --preview ]]; then
    exit 2
fi

submit() {
    local task=$1 part=$2 wall=$3 stamp reply
    shift 3
    local args=(--parsable --no-requeue "--job-name=er_lex_$task" -p "$part" -t "$wall" "$@" formal_lex.slurm "$task")
    stamp=$(date -Is)
    echo "$stamp sbatch ${args[*]}"
    if [[ $mode == --submit ]]; then
        reply=$(sbatch "${args[@]}")
        job=${reply%%;*}
        [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response $reply" >&2; exit 1; }
        printf '%s\t%s\t%s\t%s\n' "$task" "$job" "$part" "$stamp" | tee -a submitted.tsv
    else
        job=preview_$task
    fi
}
submit build short 01:00:00 --mem=32G
build=$job
deps=afterok
for pct in 50 70; do
  for seed in 0 1 2; do
    submit "fit${pct}_$seed" gpu 02:00:00 --mem=144G --gres=gpu:h200:1 --exclude=d4053 \
        "--dependency=afterok:$build" --kill-on-invalid-dep=yes
    deps=$deps:$job
  done
done
submit compare short 00:30:00 --mem=24G "--dependency=$deps" --kill-on-invalid-dep=yes
if [[ $mode == --submit ]]; then cp submitted.tsv "$archive/"; fi
