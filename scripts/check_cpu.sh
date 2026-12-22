#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
if [[ $# == 0 ]]; then
  entry=(/src/scripts/internal/check_cpu.py)
elif [[ $# == 1 && $1 == --cache ]]; then
  entry=(/src/scripts/internal/check_cache.py)
elif [[ $# == 2 && $1 == --tp && $2 =~ ^(2|4|8|16)$ ]]; then
  entry=(/src/scripts/internal/check_tp.py "$2")
else
  echo "Usage: $0 [--cache | --tp 2|4|8|16]" >&2
  exit 2
fi
check_pinned_image
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,size=512m --memory=2g --memory-swap=2g \
  --cpus="$(docker_cpu_limit 2)" \
  --pids-limit=256 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_PLUGINS= -e VLLM_TARGET_DEVICE=cpu -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HOME=/tmp -e VLLM_NO_USAGE_STATS=1 \
  -v "$PWD/vllm_ascend:/src/vllm_ascend:ro" -v "$PWD/scripts:/src/scripts:ro" \
  --entrypoint python3 "$image" -B "${entry[@]}"
