#!/bin/bash
# Run from the scratch project root. Pin the B_1 paths, training plan and all dev references.
set -euo pipefail
export LC_ALL=C
sha256sum -c - <<'EOF'
a62b3ab0ca457c692563e5ff41bf914e39cdca9027350921cdd6b659e8c2feb6  stage_b1_12735355/states.json
3b6053b78bfbbbca5e0b3fb542fcf8ddb83d5e587a2f66edc7a68496c572b846  stage_b1_12735355/data.sha256
9da286e65c8e7eb705acdee22c1a38a4496df118435d020925f46cae3412f321  stage_b1_12735355/stage_b1.json
8182997ad65dcf83dad3ea83dcdaf3150c701bf20fc757b615eafb60b00b9a23  sft_runs/scale_v1/train/full_n1024_s0/plan.json
EOF
(cd stage_b1_12735355/data && sha256sum -c ../data.sha256)
paths=$(sha256sum stage_b1_12735355/shard*/i*.json | sha256sum)
dev=$(sha256sum stage_b1_12735355/eval/{untouched,{greedy_70,random_70,surprisal_70,answer}_n1024_s0_e[1-5]}.{jsonl,summary.json} sft_runs/scale_v1/eval/full_n1024_s0_e[1-5].{jsonl,summary.json} | sha256sum)
echo "B_1 path and dev manifests: $paths $dev"
[[ ${paths%% *} == 9b6c1270c8e606ef96418958e07684565d153ed6990bbfb862728bd4d2ac6c17 ]]
[[ ${dev%% *} == b0f5329db2a4b1be9f538e3dc5a973eb511142a5ded9e40fff71cbfb12650c13 ]]
