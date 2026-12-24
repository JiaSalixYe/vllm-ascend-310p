#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use an existing build. No checkpoint, distributed worker, network or image pull.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 1 || ! $1 =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
  echo "Usage: tests/accuracy/run_gdn_tail.sh DEVICE_IDS" >&2
  exit 2
fi
IFS=, read -ra ids <<< "$1"
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "${#ids[@]}" ]] ||
  { echo "Duplicate device ID" >&2; exit 2; }
source scripts/internal/pins.sh
check_files "Overlay sources" . "$PWD/configs/overlay.sha256"
check_files "Kernel sources" . "$PWD/configs/kernels.sha256"
mounts=()
if [[ $profile_name == release ]]; then
  out=$(realpath -e build/qwen4-release)
  if [[ $arch == arm64 ]]; then select_built_snapshot "$out/arm64-artifacts-release.build"; fi
  check_pinned_image
  python3 -B scripts/internal/release.py "$out/ascend"
  verify_release_native "$out"
  mounts+=(--mount "type=bind,src=$out/ascend,dst=$ascend_pkg,readonly")
else
  check_pinned_image
  out=$(realpath -e build/qwen4-current)
fi
if [[ $arch == arm64 ]]; then
  python3 -B scripts/internal/artifacts.py "$out" "$template" "$child"
  template="$out/arm64-${template##*/}"
else
  check_files "Compiled artifacts" "$out" "$template"
fi
while read -r digest rel; do
  case "$rel" in
    recurrent_gated_delta_rule_v310/*) mounts+=(-v "$out/$rel:$vendor/$rel:ro") ;;
  esac
done < "$template"
python3 -B scripts/internal/bench_hccl.py --check "$1" 6
exec docker run --rm --pull=never --runtime=ascend --network none --shm-size=1g \
  --cpus="$(docker_cpu_limit 3)" --memory=6g --memory-swap=6g --ulimit core=0:0 \
  --pids-limit=768 --tmpfs /tmp:rw,size=512m -e ASCEND_VISIBLE_DEVICES="$1" \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e MALLOC_ARENA_MAX=2 \
  -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1 -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 \
  -e QWEN4_PATH=generic -e QWEN4_HC=fused -e QWEN4_BATCH_MODE=stable -e QWEN4_GDN_TAIL=1 \
  -v "$PWD/tests/accuracy/gdn_tail.py:/gdn_tail.py:ro" -v "$out/hc:/hc:ro" \
  -v "$template:/qwen4-artifacts.sha256:ro" "${mounts[@]}" \
  -v "$PWD/vllm_ascend/_310p/models:$ascend_pkg/_310p/models:ro" \
  -v "$PWD/vllm_ascend/_310p/attention/gdn_310.py:$ascend_pkg/_310p/attention/gdn_310.py:ro" \
  --entrypoint timeout "$image" --kill-after=15s 300s python3 -B /gdn_tail.py "${#ids[@]}"
