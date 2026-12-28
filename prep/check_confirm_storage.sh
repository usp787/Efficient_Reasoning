#!/bin/bash
#SBATCH --job-name=er_confirm_audit
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/zha.j/efficient_reasoning/logs/%x_%j.out
set -euo pipefail
umask 077
root=/scratch/zha.j/efficient_reasoning
echo "start=$(date -Is) job=$SLURM_JOB_ID node=$(hostname -s)"
trap 'echo "end=$(date -Is) status=$?"' EXIT
cd "$root"
df -hT . /tmp /dev/shm
df -i .
check-quota /scratch/zha.j
check-quota /home/zha.j
python3 - <<'PY'
from pathlib import Path
from collections import defaultdict
import os

sizes = defaultdict(list)
for d in list(Path('.').glob('stage_*/train')) + [Path('sft_runs/scale_v1/train')]:
    for ckpt in d.glob('*/ckpt_e*'):
        if ckpt.is_symlink() or not ckpt.is_dir():
            continue
        weights = list(ckpt.glob('*.safetensors'))
        complete = (ckpt/'model.safetensors.index.json').is_file()
        tag = 'partial run' if ckpt.parent.name.endswith('.partial') else 'e5' if ckpt.name=='ckpt_e5' else 'e1-4'
        sizes[(str(d),tag)].append((sum(f.stat().st_size for f in weights), int(complete)))
for (d,tag), rows in sorted(sizes.items()):
    print(d, tag, 'dirs', len(rows), 'indexed', sum(x[1] for x in rows), 'logical_GiB', round(sum(x[0] for x in rows)/2**30,2))
for tag in ('e1-4','e5','partial run'):
    rows = [x for (d,t),group in sizes.items() if t==tag for x in group]
    print('TOTAL',tag,len(rows),round(sum(x[0] for x in rows)/2**30,2),'GiB')
for sub in ('gemma4','hf_cache','ollama_models','cs6120','droneranger_wind'):
    # Bound the inspection to avoid traversing large environments on busy shared storage.
    base = Path('..') / sub
    if base.is_symlink() or not base.is_dir():
        continue
    total = seen = big = 0
    for d,dirs,files in os.walk(base):
        dirs[:] = [p for p in dirs if p not in ('envs','.venv','.git','__pycache__','site-packages','node_modules')]
        seen += len(files) + len(dirs)
        if seen > 12000:
            break
        for f in files:
            if f.endswith(('.safetensors','.gguf','.pt','.pth','.bin','.ckpt')) or 'blobs' in Path(d).parts:
                p = Path(d)/f
                if p.is_symlink() or not p.is_file():
                    continue
                size = p.stat().st_size
                if size > 128*2**20:
                    big += 1
                    total += size
    print(sub,'large model/cache files',big,'logical_GiB',round(total/2**30,2),'scan_limited',seen>12000)
PY
cd stage_confirm_12919122
sha256sum --quiet -c states.sha256
sha256sum --quiet -c data.sha256
for seed in 1 2; do
  name=greedy_70_n1024_s$seed
  cmp plan$seed.json train/$name/plan.json
  for f in eval/"$name"_e[1-5].{jsonl,summary.json}; do
    cmp "$f" "$HOME/efficient_reasoning/manifests/confirm_$((12919131+seed))/$name/${f##*/}"
  done
done
cd "$root/stage_c2_12919117/eval"
sha256sum --quiet -c ../dev.sha256
echo "Verified previous datasets, plans and dev predictions"
