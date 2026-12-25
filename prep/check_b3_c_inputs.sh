#!/bin/bash
# Run at the scratch project root before either graph starts.
set -euo pipefail
export LC_ALL=C
bash "$(dirname "$0")/check_b2_inputs.sh"
cd stage_b2_12769593
sha256sum -c - <<'EOF'
2bc50d93ea99301182e1769fac3bf0e97146531a2fbf40449b86c68179e91067  stage_b2.json
3c5fc1c4a27a266cdb050d53bf2f40d9cc6918a60be81c6b4990e325a26d4ae0  data.sha256
7af8684eda426856bac0a5757e9b076b6f1c16613718865fc133764ea7dd5028  baselines.sha256
EOF
(cd data && sha256sum --quiet -c ../data.sha256)
dev=$(sha256sum eval/*.jsonl eval/*.summary.json | sha256sum)
echo "B_2 dev manifest: $dev"
[[ ${dev%% *} == 56b9cd89e17058288845fe11843ed83f3afb43d987e14aa6677264028cbe9d7c ]]
