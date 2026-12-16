#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
check_pinned_image
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,size=512m --memory=2g --memory-swap=2g --cpus=2 \
  -v "$PWD/vllm_ascend:/src/vllm_ascend:ro" -v "$PWD/scripts:/src/scripts:ro" \
  --entrypoint python3 "$image" -B /src/scripts/internal/check_cpu.py
