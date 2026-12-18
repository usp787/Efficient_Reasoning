#!/bin/bash
#SBATCH --job-name=er_build_snapshots
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# Pilot SFT conditions with retention in Mistral tokens (build_snapshots.py). CPU only, no GPU.
#   1. offline tests (test_build_snapshots.py), inference env
#   2. build with the training env (transformers 5.20.1), which the SFT job will tokenize with
#   3. rebuild with the inference env (transformers 5.5.4, the pruner's); every output file must match byte for byte
# Inputs are the pilot's final export (job 12665156) and frozen states, checked against fixed hashes.
# Submit with `sbatch build_snapshots.slurm` from a directory holding FILES. A failed step makes the job exit 1.
# Per AGENTS.md, nothing is retried, requeued or resubmitted automatically; a capacity failure is reported.
set -euo pipefail
umask 077
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
EX=$ROOT/envs/vllm-extras
TR=$ROOT/envs/axolotl-0.21.1
RUN=$ROOT/pilot_prune/pilot256_joint
NAME=pilot256_v1
OUT=$ROOT/sft_data/$NAME
JOB=$ROOT/sft_data/jobs/$SLURM_JOB_ID
SAVE=$HOME/efficient_reasoning/manifests/sft_data_$SLURM_JOB_ID
FILES=(build_snapshots.py test_build_snapshots.py bench_prune.py chat_format.py build_snapshots.slurm)
echo "job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is)"
mkdir -p "$ROOT/sft_data/jobs"
mkdir "$JOB" "$SAVE"
for f in "${FILES[@]}"; do cp "$SLURM_SUBMIT_DIR/$f" "$JOB/"; done
cd "$JOB"
sha256sum "${FILES[@]}" | tee sources.sha256
cp "${FILES[@]}" sources.sha256 "$SAVE/"
sha256sum -c <<HASHES
0fac933a0a42857bab5bc1531b0267d840ffd24cca1ed89ff5039aaad6d21eb4  $RUN/snapshots.jsonl
4d128b0cbabdfdd72b23966c6662cc06c8c3e1afcb48a18bb9c9f462bcf91b26  $RUN/states.json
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
  [[ -d $OUT ]] && cp "$OUT"/summary.json "$OUT"/env_*.json "$SAVE/" && tar -czf "$SAVE/$NAME.tar.gz" -C "$ROOT/sft_data" "$NAME"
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

step tests 300 $AX bash -c "cd '$JOB' && '$EX/bin/python' -m unittest -v test_build_snapshots"
step build 600 $TRENV $AX "$TR/bin/python" -I "$JOB/build_snapshots.py" "$RUN" "$ROOT/models" "$OUT"
step verify 600 $AX "$EX/bin/python" -I "$JOB/build_snapshots.py" "$RUN" "$ROOT/models" "$OUT"
phase=done
