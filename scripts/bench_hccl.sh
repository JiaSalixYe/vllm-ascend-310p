#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-host, model-free TP communication probe. No pull or host networking.
set -euo pipefail
if [[ ${1:-} == --summary && ( $# == 2 || $# == 3 ) ]]; then
  # Read local logs only, without accessing Docker, a device or a checkpoint.
  exec python3 -B "$(dirname "$0")/internal/bench_hccl.py" "$@"
fi
if [[ $# != 1 || $1 == --help || $1 == --summary ]]; then
  echo "Usage: scripts/bench_hccl.sh DEVICE_IDS  (example: 0,1,2,3)"
  echo "       scripts/bench_hccl.sh --summary FIRST.log [SECOND.log]"
  [[ ${1:-} == --help ]] && exit 0
  exit 2
fi
cd "$(dirname "$0")/.."
devices=$1
[[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))+$ ]] ||
  { echo "List at least two device IDs" >&2; exit 2; }
IFS=, read -ra ids <<< "$devices"
tp=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "$tp" ]] ||
  { echo "Device IDs must be distinct" >&2; exit 2; }
source scripts/internal/pins.sh
check_pinned_image
memory=$((3*tp+3))
python3 -B scripts/internal/bench_hccl.py --check "$devices" "$memory"
exec docker run --rm --pull=never --runtime=ascend --network none --shm-size=1g \
  --cpus="$(docker_cpu_limit "$((tp+1))")" --memory="${memory}g" --memory-swap="${memory}g" \
  --pids-limit="$((256*(tp+1)))" --tmpfs /tmp:rw,size=512m \
  -e ASCEND_VISIBLE_DEVICES="$devices" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1 -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 \
  -e MALLOC_ARENA_MAX=2 -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -v "$PWD/scripts/internal/bench_hccl.py:/bench_hccl.py:ro" \
  --entrypoint timeout "$image" --kill-after=15s 300s python3 -B /bench_hccl.py "$tp"
