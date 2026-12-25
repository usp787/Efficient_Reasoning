#!/bin/bash
# Called at the scratch project root. Verify the immutable dev predictions and all continued paths.
set -euo pipefail
export LC_ALL=C
bash "$(dirname "$0")/check_b3_c_inputs.sh"
sha256sum -c - <<'EOF'
08d23ec0c28edf9386edc0965a69587a900a2e973c28b8e567cca4965ccedaa4  stage_c_12819251/shards.json
aa2cd4849e3cc8a73e675335b6d9d04dd2671739a4b5107329c0fd90cf62964e  stage_c_12819251/shard0/paths.sha256
0adf555527e1c475dfacc8b8df2b00bb7a4c7674ac4c00387f482cee81979e2f  stage_c_12819251/shard1/paths.sha256
b5d2bca333120dc4ee2b8151921798f3bd7cfe6d643d61e7fcb668242afe1f4c  stage_c_12819251/shard2/paths.sha256
87c945970fcee5c3e72c4aa21a75e3b01608e907da019d37b70e9c85ef8214be  stage_c_12819251/shard3/paths.sha256
3d7937a5e269a3abed2aac3712b92db0fc6e8db96e0acd6aa7993e8bd2773bfa  stage_c_12819251/data.sha256
2576d8341c6cee5de2f6393e123de5ce6d03ab60a39fba02e299a38d54299b31  stage_c_12819251/stage_c.json
f49dc7d003d5b6c9e00532a41d78ed22920704ea76e22a2c64c822f1d8d5625d  stage_b3_12819248/data.sha256
31b737db8e676c067cc984f7fdacf8fcd5ca823cadf8236e6c53986f986cfab0  stage_b3_12819248/stage_b3.json
af85fa8375517ebc5aa90dd7de035ff96c97b6a45cf6066573cba2cacd578f43  sft_data/scale_v1/conditions/full_n1024.jsonl
EOF
for shard in stage_c_12819251/shard[0-3]; do (cd "$shard" && sha256sum --quiet -c paths.sha256); done
for dir in stage_b3_12819248 stage_c_12819251; do
  (cd "$dir/data" && sha256sum --quiet -c ../data.sha256)
  dev=$(cd "$dir" && sha256sum eval/*.jsonl eval/*.summary.json | sha256sum)
  case "$dir" in
    stage_b3*) expected=8a1c97665f5dec65bd0be5e50570a1ee00102c7d7faff587de1bbf7a110df766 ;;
    stage_c*) expected=0de8d581a3fe4e6cd6e7479dc5232f9b89aca13b20971e9cc09a1f9d45ff06ba ;;
  esac
  echo "$dir dev manifest: $dev"
  [[ ${dev%% *} == "$expected" ]]
done
