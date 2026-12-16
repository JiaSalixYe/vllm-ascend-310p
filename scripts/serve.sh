#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} || $1 == -* || ( $# == 2 && $2 != --check ) ]]; then
  echo "Usage: $0 MODEL_DIR [--check]" >&2
  exit 2
fi
tp=${QWEN4_TP-2}
if ! [[ $tp =~ ^[1-9][0-9]*$ && $tp != 1 ]]; then
  echo "QWEN4_TP must be an integer of at least 2" >&2
  exit 2
fi
path=${QWEN4_PATH-auto}
if [[ $path == auto ]]; then
  if [[ $tp == 2 ]]; then path=tp2; else path=generic; fi
fi
mode=${QWEN4_MODE-graph-mtp}
memory=18
if [[ $path == tp2 && $tp == 2 ]]; then
  [[ $mode == graph-mtp ]] || { echo "Use QWEN4_PATH=generic to change the decode mode" >&2; exit 2; }
  prefill=${QWEN4_PREFILL-p96}
  case "$prefill" in
    p96|p96-base|p101) ;;
    *) echo "TP2 requires QWEN4_PREFILL=p96, p96-base or p101" >&2; exit 2 ;;
  esac
  profile=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2]}'
           --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
           --num-gpu-blocks-override 240 --max-model-len 262145 --max-num-batched-tokens 4096)
elif [[ $path == generic ]]; then
  prefill=${QWEN4_PREFILL-generic}
  case "$prefill" in
    generic) ;;
    eager) mode=${QWEN4_MODE-eager}
           [[ $mode == eager ]] || { echo "Unset QWEN4_PREFILL before choosing a mode" >&2; exit 2; } ;;
    *) echo "Unset QWEN4_PREFILL for the generic path" >&2; exit 2 ;;
  esac
  memory=${QWEN4_HOST_MEMORY_GIB-18}
  [[ $memory =~ ^[1-9][0-9]*$ ]] || { echo "Invalid QWEN4_HOST_MEMORY_GIB" >&2; exit 2; }
  profile=(--num-gpu-blocks-override 64 --max-model-len 9216 --max-num-batched-tokens 256)
  case "$mode" in
    graph-mtp|eager-mtp)
      profile+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}')
      width=2 ;;
    graph|eager) width=1 ;;
    *) echo "QWEN4_MODE must be graph-mtp, graph, eager-mtp or eager" >&2; exit 2 ;;
  esac
  if [[ $mode == graph* ]]; then
    profile+=(--compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$width]}")
  else
    profile+=(--enforce-eager)
  fi
else
  echo "QWEN4_PATH must be auto, generic or tp2 (only for TP2)" >&2
  exit 2
fi
model=$(realpath -e -- "$1")
cd "$(dirname "$0")/.."
configs="$PWD/configs"
if [[ ${QWEN4_IMAGE-main} == release ]]; then
  [[ $prefill != p101 ]] || { echo "P101 requires QWEN4_IMAGE=main" >&2; exit 2; }
  artifacts="$configs/artifacts-release.sha256"
  out=$(realpath -e build/qwen4-release)
  python3 -B scripts/internal/release.py "$out/ascend"
else
  artifacts="$configs/artifacts.sha256"
  out=$(realpath -e build/qwen4-current)
fi
sha256sum --strict --quiet -c configs/overlay.sha256
base=/vllm-workspace/vllm-ascend
vendor="$base/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend310p"
(cd "$model" && sha256sum --strict --quiet -c "$configs/model.sha256")
(cd "$out" && sha256sum --strict --quiet -c "$artifacts")
if [[ $prefill == p101 ]]; then
  (cd "$out" && sha256sum --strict --quiet -c "$configs/moe.sha256") ||
    { echo "P101 requires a build with CANN_OPS_TRANSFORMER. See docs/deployment.md" >&2; exit 1; }
fi
python3 scripts/internal/weights.py "$model" --size-only --tp "$tp"
# Generate indices only after validating the degree against the pinned model.
devices=${QWEN4_DEVICES-$(seq -s, 0 "$((tp - 1))")}
if ! [[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | sort -u | wc -l) != "$tp" ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | wc -l) != "$tp" ]]; then
  echo "QWEN4_DEVICES must list exactly $tp distinct device indices" >&2
  exit 2
fi
if [[ $path == generic ]]; then
  echo "Experimental generic TP$tp: $mode, 9216 tokens. Check host RAM, idle devices and HCCL connectivity." >&2
fi
mounts=(-v "$artifacts:/qwen4-artifacts.sha256:ro" -v "$configs/moe.sha256:/qwen4-moe.sha256:ro"
        -v "$model:/models:ro" -v "$out/hc:/hc:ro"
        -v "$out/model.py:/vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py:ro")
if [[ ${QWEN4_IMAGE-main} == release ]]; then
  mounts+=(-v "$out/ascend:$base/vllm_ascend:ro")
fi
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
done < "$artifacts"
source scripts/internal/pins.sh
check_pinned_image
if [[ $profile_name == release ]]; then
  # Check native extensions before the overlay hides the image's original package.
  docker run --rm --pull=never --network none --runtime runc --read-only --cap-drop ALL \
    --security-opt no-new-privileges -v "$out/ascend:/staged:ro" \
    -v "$PWD/scripts/internal/release.py:/verify.py:ro" --entrypoint python3 "$image" \
    -IB /verify.py /staged "$base/vllm_ascend"
fi
params=(--rm --pull=never --runtime=ascend --shm-size=16g --cpus=8 --memory="${memory}g" --memory-swap="${memory}g"
        -e ASCEND_VISIBLE_DEVICES="$devices" -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1
        -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 -e OMP_NUM_THREADS=1 -e HOME=/tmp
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
        -e QWEN4_PATH="$path" -e QWEN4_TP="$tp" -e QWEN4_PREFILL="$prefill"
        "${mounts[@]}")
if [[ $path == tp2 ]]; then params+=(-e P29_BATCH=1); fi
args=(serve /models --port 8000 --tensor-parallel-size "$tp" --dtype float16
      "${profile[@]}"
      --no-async-scheduling --max-num-seqs 1 --gpu-memory-utilization 0.92 --served-model-name qwen4
      --trust-remote-code --quantization ascend --language-model-only --no-enable-prefix-caching
      --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}')
if [[ ${2:-} == --check ]]; then
  docker image inspect "$image" --format '{{.Id}}'
  if [[ $profile_name == release ]]; then
    # Exercise nested read-only binds with the ordinary runtime before touching an NPU.
    docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
      --security-opt no-new-privileges "${mounts[@]}" --entrypoint python3 "$image" -IB -c '
from importlib.util import find_spec
from pathlib import Path
import sys
package = Path(sys.argv[1]) / "vllm_ascend"
if Path(find_spec("vllm_ascend").origin) != package / "__init__.py":
    sys.exit("Unexpected Ascend module path")
for path in package.rglob("*.py"):
    compile(path.read_bytes(), str(path), "exec")
' "$base"
  fi
  echo "Local files checked. No devices started."
  exit
fi
exec docker run "${params[@]}" --name qwen4-310p -p 127.0.0.1:8000:8000 \
  --stop-timeout 60 --entrypoint vllm "$image" "${args[@]}" --host 0.0.0.0
