#!/bin/bash
#SBATCH --job-name=er_b1_check
#SBATCH --partition=short
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c core.sha256
ROOT=/scratch/zha.j/efficient_reasoning
RUN=$ROOT/stage_b1_$SLURM_JOB_ID
echo "job=$SLURM_JOB_ID host=$(hostname -s) partition=$SLURM_JOB_PARTITION start=$(date -Is) run=$RUN"
mkdir "$RUN"
mkdir "$RUN"/{jobs,train,eval}
cp core.sha256 "$RUN/"
(cd "$ROOT" && sha256sum -c "$SLURM_SUBMIT_DIR/stage_b1_inputs.sha256")
OLD=$ROOT/sft_runs/scale_v1
cp "$OLD"/eval/{untouched,full_n1024_s0_e5}.{jsonl,summary.json} "$RUN/eval/"
# Protect the four already written BF16 checkpoints under new names without duplicating 54 GiB.
mkdir "$RUN/old6659"
cp -al "$OLD"/train/full_n6659_s0.partial/{ckpt_e[1-4],config.json,plan.json,train_log.jsonl} "$RUN/old6659/"
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_TOKENIZERS_PARALLELISM=false \
  APPTAINERENV_HF_HOME=$ROOT/cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 \
  APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_DO_NOT_TRACK=1 APPTAINERENV_ER_ROOT=$ROOT
ax=(apptainer exec --cleanenv -B /scratch /scratch/zha.j/cs6120/containers/vllm.sif)
ex=$ROOT/envs/vllm-extras/bin/python
tr=$ROOT/envs/axolotl-0.21.1/bin/python
env APPTAINERENV_MSLK_PYTHON_ONLY=1 "${ax[@]}" "$tr" -m unittest -v test_train_sft
"${ax[@]}" "$ex" -m unittest -v test_eval_student test_prune_greedy test_build_snapshots test_stage_b1
"${ax[@]}" "$ex" -I -u "$PWD/stage_b1.py" freeze "$ROOT" "$RUN"
(cd "$RUN" && sha256sum states.json > states.sha256)
cp "$RUN/states.sha256" "$SLURM_SUBMIT_DIR/"
echo "READY $RUN end=$(date -Is)"
