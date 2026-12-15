#!/bin/bash
#SBATCH --job-name=er_setup_envs
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#
# CPU-only. Builds the two Python environments the reproduction plan needs, on top of the existing,
# immutable vLLM 0.19.1 container (Python 3.12.13), and tests file locking from a compute node.
# Not yet run (prepared 2026-12-15 while Explorer compute was in the MGHPCC cooling emergency).
# Submit by hand (sbatch ~/efficient_reasoning/slurm/setup_envs.slurm) only once the capacity
# situation allows it; per AGENTS.md: no automatic retries, report a capacity failure, leave a pending job pending.
#
#   envs/vllm-extras        venv with --system-site-packages: container vLLM/torch/transformers + data/grading extras
#   envs/axolotl-0.21.1     isolated venv: Axolotl 0.21.1 + torch 2.14.1+cu126. The H200 nodes ran NVIDIA driver
#                           570.86.15 on 2026-12-04 (CUDA <= 12.8), so CUDA 13 wheels would not load there.
#                           Re-check `nvidia-smi` in the first GPU job; maintenance may change the driver.
set -euo pipefail
ROOT=/scratch/zha.j/efficient_reasoning
SIF=/scratch/zha.j/cs6120/containers/vllm.sif
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) start=$(date -Is)"

# 0. POSIX locks hung on /scratch and /home from login node explorer-02 on 2026-12-15 (they worked on xfer-00).
#    Anything using filelock (HF hub, datasets cache, vLLM/torch.compile/triton caches) would hang the same way.
LT=$ROOT/logs/locktest_${SLURM_JOB_ID:-local}
if timeout 15 flock -n "$LT" -c true; then echo "LOCKTEST scratch flock OK"; else echo "LOCKTEST scratch flock FAILED/HUNG rc=$?"; fi
rm -f "$LT"

export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONPATH= APPTAINERENV_PIP_NO_CACHE_DIR=1
[ -z "${https_proxy:-}" ] || export APPTAINERENV_https_proxy=$https_proxy APPTAINERENV_http_proxy=${http_proxy:-$https_proxy}
AX="apptainer exec --cleanenv -B /scratch $SIF"

# 1. Inference/data extras. The container lacks datasets, pyarrow, math_verify, jsonlines, json_repair, scipy, matplotlib.
#    Constraints = the container's own freeze, so nothing it ships gets upgraded.
EX=$ROOT/envs/vllm-extras
rm -rf "$EX"
$AX python3 -m venv --system-site-packages "$EX"
$AX "$EX/bin/python" -m pip install -q -c "$ROOT/envs/vllm-0.19.1-container-freeze.txt" \
    datasets pyarrow math-verify jsonlines json-repair scipy matplotlib
$AX "$EX/bin/python" -m pip freeze --local > "$ROOT/envs/vllm-extras-freeze.txt"
$AX "$EX/bin/python" -I -c "import vllm, torch, transformers, datasets, pyarrow, math_verify, jsonlines, json_repair, scipy, matplotlib; \
print('EXTRAS OK vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'datasets', datasets.__version__)"

# 2. Training env: isolated venv on the container's Python. Run training as
#    apptainer exec --nv --cleanenv -B /scratch $SIF $ROOT/envs/axolotl-0.21.1/bin/axolotl train <cfg>
TR=$ROOT/envs/axolotl-0.21.1
CU=https://download.pytorch.org/whl/cu126
rm -rf "$TR"
$AX python3 -m venv "$TR"
$AX "$TR/bin/python" -m pip install -q --upgrade pip
$AX "$TR/bin/python" -m pip install -q "torch==2.14.1" --index-url "$CU"
echo "torch==2.14.1" > "$ROOT/envs/axolotl-constraints.txt"
$AX "$TR/bin/python" -m pip install -q "axolotl==0.21.1" --extra-index-url "$CU" -c "$ROOT/envs/axolotl-constraints.txt"
$AX "$TR/bin/python" -m pip freeze > "$ROOT/envs/axolotl-0.21.1-freeze.txt"
$AX "$TR/bin/python" -I -c "import torch, transformers, peft, trl, accelerate, axolotl; \
assert '+cu126' in torch.__version__, torch.__version__; \
print('AXOLOTL OK axolotl', axolotl.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__)"

du -sh "$EX" "$TR"
echo "done $(date -Is)"
