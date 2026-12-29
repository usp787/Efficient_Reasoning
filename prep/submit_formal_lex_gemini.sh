#!/bin/bash
# From prep, use --bundle NEW_DIR. On Explorer, run the bundled copy with --submit.
# Default is --preview. Uses -p gpu for all H200 allocations per AGENTS.md.
set -euo pipefail
umask 077
cd "$(dirname "$0")"

if [[ ${1:-} == --bundle ]]; then
  dst=$2
  mkdir "$dst"
  cp formal_lex_gemini.py test_formal_lex_gemini.py formal_lex_gemini.slurm submit_formal_lex_gemini.sh \
     build_snapshots.py bench_prune.py bench_torch.py chat_format.py eval_student.py \
     prune_calib.py prune_greedy.py prune_parity_vllm.py prune_pilot.py \
     stage_b1.py stage_b1_compare.py stage_b2.py stage_b3_c.py stage_c2.py stage_confirm.py stage_mask.py \
     teacher_sample.py train_sft.py "$dst/"
  (cd "$dst" && sha256sum *.py *.sh *.slurm > bundle.sha256)
  exit
fi

mode=${1:---preview}
root=/scratch/zha.j/efficient_reasoning
run=$root/formal_lex_gemini_v1
archive=$HOME/efficient_reasoning/manifests/formal_lex_gemini_v1

if [[ $mode == --submit ]]; then
  sha256sum --quiet -c bundle.sha256
  [[ -d $root/logs && ! -e $run && ! -e $archive && ! -e submitted.tsv ]]
  mkdir "$run" "$archive"
  mkdir "$run/jobs" "$run/train" "$run/eval"
  cp bundle.sha256 "$run/"
  cp bundle.sha256 "$archive/"
  (set -C; : > submitted.tsv)
elif [[ $mode != --preview ]]; then
  echo "Expected --bundle NEW_DIR, --preview or --submit" >&2
  exit 2
fi

submit() {
  local task=$1 part=$2 wall=$3 reply stamp
  shift 3
  local args=(--parsable --no-requeue "--job-name=er_flx_gem_$task" -p "$part" -t "$wall" "$@" formal_lex_gemini.slurm "$task")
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

submit build short 00:45:00 --mem=32G
build=$job
gpu=(--mem=96G --gres=gpu:h200:1 --exclude=d4053 "--dependency=afterok:$build" --kill-on-invalid-dep=yes)
submit r70 gpu 04:00:00 "${gpu[@]}"
r70=$job
submit r50 gpu 04:00:00 "${gpu[@]}"
r50=$job
submit compare short 00:30:00 --mem=24G "--dependency=afterok:$r70:$r50" --kill-on-invalid-dep=yes
if [[ $mode == --submit ]]; then cp submitted.tsv "$archive/"; fi
