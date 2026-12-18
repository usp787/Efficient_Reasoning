#!/bin/bash
#SBATCH --job-name=er_stage_a
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Stage A of reproduction_plan.md on the 256-example pilot: does the student learn from the teacher's reasoning?
#   tests      offline checks of train_sft.py and eval_student.py on this node, in the training and inference envs,
#              including the real Mistral tokenizer, the dev split and the authors' grader
#   untouched  dev evaluation of Mistral-7B-Instruct-v0.3 as downloaded (eval_student.py)
#   full       SFT on the teacher's full responses (train_sft.py), then dev evaluation after epochs 1 to 5
#   answer     the same with the teacher's answer text alone
#   compare    accuracy table, paired bootstrap intervals and the gate: at the end of the schedule (epoch 5), full SFT
#              must beat both answer-only SFT and the untouched student, with 95% intervals above zero
# The epoch 1-4 evaluations are diagnostics; no checkpoint is chosen on dev. Outputs go to RUN, a fixed directory.
# Finished training runs and evaluations are skipped, so a job submitted by hand later continues where this one
# stopped. Submit with `sbatch stage_a.slurm` from a directory holding FILES. A failed step ends the job with exit 1.
# Per AGENTS.md, nothing is retried, requeued or resubmitted automatically; a capacity failure is reported.
set -euo pipefail
umask 077
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
TR=$ROOT/envs/axolotl-0.21.1
BASE=$ROOT/models/Mistral-7B-Instruct-v0.3
DATA=$ROOT/sft_data/pilot256_v1
RUN=$ROOT/sft_runs/pilot256_v1
SEED=0
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/stage_a_$SLURM_JOB_ID
FILES=(train_sft.py eval_student.py test_train_sft.py test_eval_student.py chat_format.py teacher_sample.py stage_a.slurm)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$RUN/jobs" "$RUN/train" "$RUN/eval"
mkdir "$JOB" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$JOB/"; done
cd "$JOB"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
sha256sum -c <<HASHES
94b8b278a7e723d75baeb57269b3b04029b5ae7c2a381b30aec76b8d56174570  $DATA/conditions/full.jsonl
6ef6fefe8ba5126452952b39020e0d5c294590b4b82f036d81ba90f9ad71368c  $DATA/conditions/answer.jsonl
b2217a70a31fe7d0e646979b9d04b3a79283fb668296888b6d8f0d060d6a6097  $ROOT/data/raw/greedy-token-pruner__gsm8k/data/dev-00000-of-00001.parquet
e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016  $BASE/model.safetensors.index.json
affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99  $BASE/config.json
e88c8f4a91a656fec20c77c09b2559174928bf9b851906631d9e8be09e1d3b6a  $ROOT/repos/greedy-token-pruner/code/sample_teacher.py
HASHES
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

CACHE=$ROOT/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$CACHE/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$CACHE/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$CACHE/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$CACHE/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_ER_ROOT=$ROOT
# --cleanenv drops Slurm's GPU selection; pass it on explicitly.
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
  export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
fi
AX="apptainer exec --nv --cleanenv -B /scratch $SIF"
# Training env: mslk's native library cannot load with torch 2.14.1 (see smoke_gpu.slurm); skip it.
TRENV="env APPTAINERENV_MSLK_PYTHON_ONLY=1"

phase=setup
monitor=
finish() {
  local rc=$?
  trap - EXIT
  set +e
  [[ -n $monitor ]] && { kill "$monitor"; wait "$monitor"; } 2>/dev/null
  # Small files only (home is nearly full): training configs and logs, evaluation summaries and predictions.
  for d in "$RUN"/train/*/; do
    [[ -f $d/config.json ]] || continue
    n=$(basename "$d")
    mkdir -p "$SAVE/train/$n"
    cp "$d"config.json "$d"train_log.jsonl "$d"train_summary.json "$SAVE/train/$n/" 2>/dev/null
  done
  ls "$RUN"/eval/*.summary.json > /dev/null 2>&1 && tar -czf "$SAVE/eval.tar.gz" -C "$RUN" eval
  cp "$JOB/compare.json" "$JOB/gpu.csv" "$SAVE/" 2>/dev/null
  echo "end=$(date -Is) phase=$phase rc=$rc"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 10 > "$JOB/gpu.csv" &
monitor=$!

step() {  # step <name> <timeout seconds> <command...>
  phase=$1
  local limit=$2 t=$SECONDS
  shift 2
  echo "== $phase start $(date -Is)"
  timeout "$limit" "$@"
  echo "== $phase end $(date -Is) ($((SECONDS - t))s)"
}

step tests-train 600 $TRENV $AX bash -c "cd '$JOB' && '$TR/bin/python' -m unittest -v test_train_sft"
step tests-eval 600 $AX bash -c "cd '$JOB' && '$EX/bin/python' -m unittest -v test_eval_student"
step eval-untouched 1200 $AX "$EX/bin/python" -I "$JOB/eval_student.py" generate "$ROOT" "$BASE" "$RUN/eval/untouched.jsonl"
for cond in full answer; do
  name=${cond}_s$SEED
  step "train-$name" 2400 $TRENV $AX "$TR/bin/python" -I "$JOB/train_sft.py" "$ROOT" "$DATA/conditions/$cond.jsonl" \
    "$RUN/train/$name" --seed "$SEED"
  for e in 1 2 3 4 5; do
    step "eval-${name}_e$e" 1200 $AX "$EX/bin/python" -I "$JOB/eval_student.py" generate "$ROOT" \
      "$RUN/train/$name/ckpt_e$e" "$RUN/eval/${name}_e$e.jsonl"
  done
done
step compare 600 $AX "$EX/bin/python" -I "$JOB/eval_student.py" compare "$RUN/eval" "$JOB/compare.json" \
  --pairs full_s0_e5:answer_s0_e5 full_s0_e5:untouched answer_s0_e5:untouched \
  --gate full_s0_e5:answer_s0_e5 full_s0_e5:untouched
phase=done
