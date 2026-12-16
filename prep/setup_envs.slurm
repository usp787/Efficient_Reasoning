#!/bin/bash
#SBATCH --job-name=er_setup_envs
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
#SBATCH --no-requeue
#
# CPU-only. Builds the two Python environments the reproduction plan needs, on top of the existing,
# immutable vLLM 0.19.1 container (Python 3.12.13), and tests file locking from a compute node.
# Ran as job 12640624 on c0596, 2026-12-15 (65 min; most of it pip writing small files to VAST /scratch).
# Both envs were built; only the old CPU-side import test failed (see step 2). Rerunning rebuilds both envs.
# Per AGENTS.md: no automatic retries, report a capacity failure, leave a pending job pending.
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
#    Anything using filelock (HF hub, datasets cache, vLLM/torch.compile/triton caches) would hang the same way,
#    so stop here rather than build environments whose tools cannot run on this node.
LT=$ROOT/logs/locktest_${SLURM_JOB_ID:-local}
if timeout 15 flock -n "$LT" -c true; then
  echo "LOCKTEST scratch flock OK"; rm -f "$LT"
else
  rc=$?; rm -f "$LT"
  echo "LOCKTEST scratch flock FAILED/HUNG rc=$rc on $(hostname -s); point caches at node-local /tmp before using this node"
  exit 1
fi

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
#    APPTAINERENV_PREPEND_PATH=$ROOT/envs/axolotl-0.21.1/bin APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_MSLK_PYTHON_ONLY=1 \
#      apptainer exec --nv --cleanenv -B /scratch $SIF axolotl train <cfg> --launcher python
#    Axolotl's default launcher runs `accelerate launch` from PATH. Without the prepend that is the container's
#    /usr/local/bin/accelerate (Accelerate 1.13.0 on the container's Python, which has no Axolotl), not the env's 1.15.0.
#    `--launcher python` also avoids the accelerate subprocess for single-GPU training.
#    MSLK_PYTHON_ONLY=1: xformers pulls in mslk, and mslk 1.1.1+cu126 (the newest mslk built for CUDA 12) was compiled
#    against an older torch. Its native library cannot load with torch 2.14.1 even on a GPU node (two c10 symbols are
#    missing; GPU job 12643960). torchao and peft then fail to import and transformers cannot load any model.
#    mslk's own switch skips the native library, as xformers does by itself; BF16 SFT does not use those kernels.
TR=$ROOT/envs/axolotl-0.21.1
CU=https://download.pytorch.org/whl/cu126
rm -rf "$TR"
$AX python3 -m venv "$TR"
$AX "$TR/bin/python" -m pip install -q --upgrade pip
$AX "$TR/bin/python" -m pip install -q "torch==2.14.1" --index-url "$CU"
echo "torch==2.14.1" > "$ROOT/envs/axolotl-constraints.txt"
$AX "$TR/bin/python" -m pip install -q "axolotl==0.21.1" --extra-index-url "$CU" -c "$ROOT/envs/axolotl-constraints.txt"
$AX "$TR/bin/python" -m pip freeze > "$ROOT/envs/axolotl-0.21.1-freeze.txt"
$AX "$TR/bin/python" -m pip check
# Metadata check only. `import transformers/peft/axolotl` cannot succeed on a CPU node: torchao loads mslk.so, which
# links libcuda.so.1 and libnvidia-ml.so.1 (driver libraries that `apptainer exec --nv` provides on a GPU node).
# Job 12640624 (2026-12-15) failed exactly there after a complete install. On a GPU node mslk still fails (see above);
# imports and a model load are tested by smoke_gpu.slurm.
$AX "$TR/bin/python" -I -c "import importlib.metadata as m; v = {p: m.version(p) for p in ['axolotl','torch','transformers','peft','trl','accelerate','torchao','xformers']}; \
assert '+cu126' in v['torch'], v['torch']; print('AXOLOTL INSTALLED', v)"
# With the PATH prepend, every launcher Axolotl may call must come from the training env.
APPTAINERENV_PREPEND_PATH="$TR/bin" $AX bash -c 'for c in axolotl accelerate torchrun python; do p=$(command -v $c); echo "PATH $c -> $p"; case "$p" in '"$TR"'/bin/*) ;; *) exit 1;; esac; done'

du -sh "$EX" "$TR"
echo "done $(date -Is)"
