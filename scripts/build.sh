#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --strict --quiet -c configs/overlay.sha256
source scripts/internal/pins.sh
check_pinned_image
extra=()
if [[ -n ${CANN_OPS_TRANSFORMER:-} ]]; then
  [[ $profile_name == main ]] || { echo "P101 requires QWEN4_IMAGE=main" >&2; exit 2; }
  headers=$(realpath -e -- "$CANN_OPS_TRANSFORMER/gmm/quant_grouped_matmul_dequant/op_kernel")
  test -d "$headers"
  extra=(-v "$headers:/gmm98:ro" -e BUILD_MOE=1)
fi
if [[ $profile_name == release ]]; then
  src=$(realpath -e -- "${VLLM_ASCEND_SRC:-build/vllm-ascend-7cb14fdba}/vllm_ascend") ||
    { echo "Set VLLM_ASCEND_SRC to the pinned Ascend source tree. See docs/deployment.md" >&2; exit 1; }
  test -d "$src"
  extra+=(-v "$src:/upstream:ro" -e BUILD_RELEASE=1)
fi
mkdir -p build
out=$(mktemp -d "$PWD/build/qwen4.XXXXXXXX")
docker run --rm --pull=never --network none --runtime runc --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,exec,size=2g --tmpfs /out:rw,size=64m \
  --cpus=2 --memory=4g --memory-swap=4g -e HOME=/tmp -e OMP_NUM_THREADS=1 \
  -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1 -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 \
  -v "$PWD/scripts:/src/scripts:ro" -v "$PWD/csrc/hc:/hc:ro" \
  -v "$PWD/configs:/src/configs:ro" -v "$PWD/patches:/src/patches:ro" \
  -v "$PWD/csrc:/src/csrc:ro" -v "$PWD/vllm_ascend:/src/vllm_ascend:ro" \
  "${extra[@]}" --entrypoint bash "$image" -ec 'python3 -B /src/scripts/internal/build.py >&2; tar -C /out -cf - .' | tar -C "$out" -xf -
if [[ $profile_name == release ]]; then
  ln -sfnT "${out##*/}" build/qwen4-release
else
  ln -sfnT "${out##*/}" build/qwen4-current
fi
