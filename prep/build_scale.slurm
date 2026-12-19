#!/bin/bash
#SBATCH --job-name=er_build_scale
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Nested training subsets for the data-scaling check after Stage A (build_scale.py). CPU only, no GPU.
#   1. offline tests (test_build_scale.py, test_build_snapshots.py), inference env
#   2. build with the training env (transformers 5.20.1), which the SFT jobs will tokenize with
#   3. rebuild with the inference env (transformers 5.5.4); every output file must match byte for byte
#   4. copy the untouched student's dev evaluation from Stage A (job 12710306) into the scaling run's evaluation
#      folder, so that each scaling job compares against the same baseline without evaluating it again
# Inputs are checked against fixed hashes. Submit with `sbatch build_scale.slurm` from a directory holding FILES.
# A failed step makes the job exit 1. Per AGENTS.md, nothing is retried, requeued or resubmitted automatically; a
# capacity failure is reported.
set -euo pipefail
umask 077
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
TR=$ROOT/envs/axolotl-0.21.1
TEACHER=$ROOT/teacher/qwen2.5-7b-instruct_train_n10_t0.7
PILOT=$ROOT/sft_data/pilot256_v1
NAME=scale_v1
OUT=$ROOT/sft_data/$NAME
EVAL=$ROOT/sft_runs/$NAME/eval
JOB=$ROOT/sft_data/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/sft_data_$SLURM_JOB_ID
FILES=(build_scale.py test_build_scale.py build_snapshots.py test_build_snapshots.py bench_prune.py chat_format.py
       teacher_sample.py build_scale.slurm)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$ROOT/sft_data/jobs"
mkdir "$JOB" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$JOB/"; done
cd "$JOB"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
sha256sum -c <<HASHES
8dd8b8a7870bd3aeb715fd68c46c741a4ffa1a59a1c9d3ef48aaf6c29ba39064  $TEACHER/pool.jsonl
b4d3b7b9747fff5c87cdac49d620f07239fc5a9bd26caab463c74b27adfd559b  $TEACHER/select_summary.json
94b8b278a7e723d75baeb57269b3b04029b5ae7c2a381b30aec76b8d56174570  $PILOT/conditions/full.jsonl
6ef6fefe8ba5126452952b39020e0d5c294590b4b82f036d81ba90f9ad71368c  $PILOT/conditions/answer.jsonl
ae70b47dfbb92b05ea9e414f3606240958c7d47ec382b770790d1517c42fe41c  $ROOT/sft_runs/pilot256_v1/eval/untouched.jsonl
175b65e3269325331495b979056968c219a752d66c6c594ed7f531e78f942535  $ROOT/sft_runs/pilot256_v1/eval/untouched.summary.json
HASHES
[[ -e $OUT ]] && echo "NOTE $OUT already exists: both builds below verify it instead of writing it"

export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$ROOT/cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_DO_NOT_TRACK=1
AX="apptainer exec --cleanenv -B /scratch $SIF"
# Training env: mslk's native library cannot load with torch 2.14.1 (see smoke_gpu.slurm); skip it.
TRENV="env APPTAINERENV_MSLK_PYTHON_ONLY=1"

phase=setup
finish() {
  local rc=$?
  trap - EXIT
  set +e
  [[ -d $OUT ]] && cp "$OUT"/summary.json "$OUT"/subsets.json "$OUT"/env_*.json "$SAVE/"
  echo "end=$(date -Is) phase=$phase rc=$rc"
  exit "$rc"
}
trap finish EXIT

step() {  # step <name> <timeout seconds> <command...>
  phase=$1
  local limit=$2
  shift 2
  echo "== $phase start $(date -Is)"
  timeout "$limit" "$@"
  echo "== $phase end $(date -Is) rc=0"
}

step tests 300 $AX bash -c "cd '$JOB' && '$EX/bin/python' -m unittest -v test_build_scale test_build_snapshots"
step build 1200 $TRENV $AX "$TR/bin/python" -I "$JOB/build_scale.py" "$ROOT" "$OUT"
step verify 1200 $AX "$EX/bin/python" -I "$JOB/build_scale.py" "$ROOT" "$OUT"
phase=baseline
mkdir -p "$EVAL"
for f in untouched.jsonl untouched.summary.json; do
  if [[ -e $EVAL/$f ]]; then
    cmp "$ROOT/sft_runs/pilot256_v1/eval/$f" "$EVAL/$f"
  else
    cp "$ROOT/sft_runs/pilot256_v1/eval/$f" "$EVAL/$f.tmp" && mv "$EVAL/$f.tmp" "$EVAL/$f"
  fi
done
(cd "$OUT" && sha256sum conditions/*.jsonl subsets.json) | tee "$JOB/scale_v1.sha256"
cp "$JOB/scale_v1.sha256" "$SAVE/"
phase=done
