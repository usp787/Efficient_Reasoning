#!/bin/bash
#SBATCH --job-name=er_scale
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Data-scaling check after Stage A. In job 12710306, full-trace SFT on the 256-example pilot tied the untouched
# student (+0.6 pp, 95% CI [-5.2, +6.4]). This trains one condition at one training-set size per job:
#     sbatch -p <partition> -t <limit> scale_sft.slurm <full|answer> <N>
# with N one of the nested subsets of build_scale.py (1024, 2048, 4096, or 6659, the whole pool).
#   tests    offline checks of train_sft.py and eval_student.py, as in stage_a.slurm
#   train    train_sft.py with the pilot's recipe unchanged: 5 epochs, batch 28, lr 5e-6 with HF cosine and 10%
#            warm-up, fp32 master weights. The number of updates grows with N: 183, 366, 732 and 1,190 (the paper
#            used 1,200 updates on its 6,650 examples).
#   eval     dev evaluation after epochs 1 to 5 (eval_student.py), no checkpoint chosen on dev
#   compare  every epoch against the untouched student (Stage A's evaluation, copied by build_scale.slurm); for a
#            full-trace run, the Stage A gate at epoch 5 against the untouched student
# The training data, the base model, the dev split, the grader and the baseline are checked against fixed hashes.
# A finished training run or evaluation is skipped, so a job submitted by hand later continues where this one
# stopped. A failed step ends the job with exit 1. Per AGENTS.md, nothing is retried, requeued or resubmitted
# automatically; a capacity failure is reported.
set -euo pipefail
umask 077
COND=${1:?condition: full or answer}
N=${2:?training-set size}
[[ $COND == full || $COND == answer ]] || { echo "unknown condition $COND"; exit 2; }
[[ $N =~ ^(1024|2048|4096|6659)$ ]] || { echo "unknown size $N"; exit 2; }
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
TR=$ROOT/envs/axolotl-0.21.1
BASE=$ROOT/models/Mistral-7B-Instruct-v0.3
DATA=$ROOT/sft_data/scale_v1
RUN=$ROOT/sft_runs/scale_v1
SEED=0
NAME=${COND}_n${N}_s$SEED
JOB=$RUN/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/scale_$SLURM_JOB_ID
FILES=(train_sft.py eval_student.py test_train_sft.py test_eval_student.py chat_format.py teacher_sample.py
       scale_sft.slurm scale_v1.sha256)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION condition=$COND examples=$N start=$(date -Is)"
mkdir -p "$RUN/jobs" "$RUN/train" "$RUN/eval"
mkdir "$JOB" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$JOB/"; done
cd "$JOB"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
grep -E " (conditions/${COND}_n${N}\.jsonl|subsets\.json)\$" scale_v1.sha256 > inputs.sha256
[[ $(wc -l < inputs.sha256) -eq 2 ]] || { echo "scale_v1.sha256 lacks ${COND}_n$N"; exit 1; }
(cd "$DATA" && sha256sum -c "$JOB/inputs.sha256")
sha256sum -c <<HASHES
b2217a70a31fe7d0e646979b9d04b3a79283fb668296888b6d8f0d060d6a6097  $ROOT/data/raw/greedy-token-pruner__gsm8k/data/dev-00000-of-00001.parquet
e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016  $BASE/model.safetensors.index.json
affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99  $BASE/config.json
e88c8f4a91a656fec20c77c09b2559174928bf9b851906631d9e8be09e1d3b6a  $ROOT/repos/greedy-token-pruner/code/sample_teacher.py
ae70b47dfbb92b05ea9e414f3606240958c7d47ec382b770790d1517c42fe41c  $RUN/eval/untouched.jsonl
175b65e3269325331495b979056968c219a752d66c6c594ed7f531e78f942535  $RUN/eval/untouched.summary.json
HASHES
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

CACHE=$ROOT/cache
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$CACHE/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=$CACHE/vllm \
  APPTAINERENV_TRITON_CACHE_DIR=$CACHE/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
  APPTAINERENV_XDG_CACHE_HOME=$CACHE/xdg APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_ER_ROOT=$ROOT APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID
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
  # Small files only (home is nearly full): the training config, log and summary, and this run's evaluations.
  d=$RUN/train/$NAME
  [[ -d $d ]] || d=$RUN/train/$NAME.partial
  [[ -f $d/config.json ]] && cp "$d"/config.json "$d"/train_log.jsonl "$d"/train_summary.json "$SAVE/" 2>/dev/null
  ls "$RUN"/eval/"${NAME}"_e*.summary.json > /dev/null 2>&1 &&
    tar -czf "$SAVE/eval.tar.gz" -C "$RUN" $(cd "$RUN" && ls eval/"${NAME}"_e*.jsonl eval/"${NAME}"_e*.summary.json)
  cp "$JOB/compare.json" "$JOB/gpu.csv" "$SAVE/" 2>/dev/null
  echo "end=$(date -Is) phase=$phase rc=$rc"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm --format=csv -l 10 > "$JOB/gpu.csv" &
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
# Stage A's updates took 0.14 s per sequence; allow about twice that, plus loading and checkpoints.
step "train-$NAME" $((900 + N * 5 * 3 / 10)) $TRENV $AX "$TR/bin/python" -I "$JOB/train_sft.py" "$ROOT" \
  "$DATA/conditions/${COND}_n$N.jsonl" "$RUN/train/$NAME" --seed "$SEED" --examples "$N"
pairs=()
for e in 1 2 3 4 5; do
  step "eval-${NAME}_e$e" 1200 $AX "$EX/bin/python" -I "$JOB/eval_student.py" generate "$ROOT" \
    "$RUN/train/$NAME/ckpt_e$e" "$RUN/eval/${NAME}_e$e.jsonl"
  pairs+=("${NAME}_e$e:untouched")
done
gate=()
[[ $COND == full ]] && gate=(--gate "${NAME}_e5:untouched")
step compare 600 $AX "$EX/bin/python" -I "$JOB/eval_student.py" compare "$RUN/eval" "$JOB/compare.json" \
  --pairs "${pairs[@]}" "${gate[@]}"
phase=done
