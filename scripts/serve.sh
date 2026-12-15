#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} || $1 == -* || ( $# == 2 && $2 != --check ) ]]; then
  echo "Usage: $0 MODEL_DIR [--check]" >&2
  exit 2
fi
prefill=${QWEN4_PREFILL-p96}
case "$prefill" in
  p96|p96-base|p101) ;;
  *) echo "QWEN4_PREFILL must be p96, p96-base or p101" >&2; exit 2 ;;
esac
model=$(realpath -e -- "$1")
cd "$(dirname "$0")/.."
configs="$PWD/configs"
out=$(realpath -e build/qwen4-current)
sha256sum --strict --quiet -c configs/overlay.sha256
base=/vllm-workspace/vllm-ascend
vendor="$base/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend310p"
(cd "$model" && sha256sum --strict --quiet -c "$configs/model.sha256")
(cd "$out" && sha256sum --strict --quiet -c "$configs/artifacts.sha256")
if [[ $prefill == p101 ]]; then
  (cd "$out" && sha256sum --strict --quiet -c "$configs/moe.sha256") ||
    { echo "P101 requires a build with CANN_OPS_TRANSFORMER. See docs/deployment.md" >&2; exit 1; }
fi
python3 scripts/internal/weights.py "$model" --size-only
mounts=(-v "$model:/models:ro" -v "$out/hc:/hc:ro"
        -v "$out/model.py:/vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py:ro")
while read -r rel; do
  test -e "$PWD/$rel"
  mounts+=(-v "$PWD/$rel:$base/$rel:ro")
done < "$configs/mounts.txt"
# Mount only the GDN files covered by the checksum manifest.
while read -r digest rel; do
  case "$rel" in
    chunk_fwd_o_vllm/*|recurrent_gated_delta_rule_v310/*)
      mounts+=(-v "$out/$rel:$vendor/$rel:ro") ;;
  esac
done < "$configs/artifacts.sha256"
source scripts/internal/pins.sh
params=(--rm --pull=never --runtime=ascend --shm-size=16g --cpus=8 --memory=18g --memory-swap=18g
        -e ASCEND_VISIBLE_DEVICES=0,1 -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1
        -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 -e OMP_NUM_THREADS=1 -e HOME=/tmp
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
        -e P29_BATCH=1 -e QWEN4_PREFILL="$prefill"
        -e P29_PROOF=b83107ef216b8fd7096bc18818668543f4cb2b37d08a25f37582b9e990f0022c,f059bbfe93dbed12388b237144170c7b183de6f1601834230a384ca8231da532,b0d7725232b91904ff74b47894322f954248ade53de08cec53615695a4d4b4bd
        -e P20_SPLIT_PROOF=1e4d5e7679e3cacd6d1679f3da0d940fc93f6bd4c5aa6e261f7462b14834bc66,ce9d0a128b4cc20e872dacc3d2834af5d6fce5308422ce35b9a3e569ef2a2b49
        "${mounts[@]}")
args=(serve /models --port 8000 --tensor-parallel-size 2 --dtype float16
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2]}'
      --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
      --num-gpu-blocks-override 240 --max-model-len 262145 --max-num-batched-tokens 4096
      --no-async-scheduling --max-num-seqs 1 --gpu-memory-utilization 0.92 --served-model-name qwen4
      --trust-remote-code --quantization ascend --language-model-only --no-enable-prefix-caching
      --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}')
if [[ ${2:-} == --check ]]; then
  docker image inspect "$image" --format '{{.Id}}'
  echo "Local files checked. No devices started."
  exit
fi
exec docker run "${params[@]}" --name qwen4-310p -p 127.0.0.1:8000:8000 \
  --stop-timeout 60 --entrypoint vllm "$image" "${args[@]}" --host 0.0.0.0
