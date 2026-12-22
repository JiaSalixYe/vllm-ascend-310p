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
# The tuned TP2 kernels require their original cache geometry. An explicit
# scheduling override selects the paged path unless the caller pins a path.
path=${QWEN4_PATH-auto}
custom=false
if [[ -v QWEN4_MAX_MODEL_LEN || -v QWEN4_MAX_NUM_BATCHED_TOKENS ||
      -v QWEN4_MAX_NUM_SEQS || -v QWEN4_NUM_GPU_BLOCKS ]]; then
  custom=true
fi
if [[ $path == auto ]]; then
  if [[ $tp == 2 && $custom == false ]]; then path=tp2; else path=generic; fi
fi
seqs=${QWEN4_MAX_NUM_SEQS-1}
mode=${QWEN4_MODE-graph-mtp}
ple_indices=${QWEN4_PLE_INDICES-exact}
[[ $ple_indices == checkpoint || $ple_indices == exact ]] ||
  { echo "QWEN4_PLE_INDICES must be checkpoint or exact" >&2; exit 2; }
ple_lookup=${QWEN4_PLE_LOOKUP-prefetch}
case "$ple_lookup" in
  legacy|mapped|prefetch) ;;
  *) echo "QWEN4_PLE_LOOKUP must be legacy, mapped or prefetch" >&2; exit 2 ;;
esac
memory=18
if [[ $path == tp2 && $tp == 2 ]]; then
  [[ $custom == false ]] || { echo "Unset the scheduling overrides or use QWEN4_PATH=generic" >&2; exit 2; }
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
  qsa=${QWEN4_QSA-auto}
  case "$qsa" in
    auto|local) ;;
    *) echo "QWEN4_QSA must be auto or local" >&2; exit 2 ;;
  esac
  prefill=${QWEN4_PREFILL-generic}
  case "$prefill" in
    generic) ;;
    eager) mode=${QWEN4_MODE-eager}
           [[ $mode == eager ]] || { echo "Unset QWEN4_PREFILL before choosing a mode" >&2; exit 2; } ;;
    *) echo "Unset QWEN4_PREFILL for the generic path" >&2; exit 2 ;;
  esac
  memory=${QWEN4_HOST_MEMORY_GIB-18}
  [[ $memory =~ ^[1-9][0-9]*$ ]] || { echo "Invalid QWEN4_HOST_MEMORY_GIB" >&2; exit 2; }
  length=${QWEN4_MAX_MODEL_LEN-9216}
  batch=${QWEN4_MAX_NUM_BATCHED_TOKENS-256}
  # Let vLLM size the cache from available memory for custom workloads.
  blocks=${QWEN4_NUM_GPU_BLOCKS-auto}
  if [[ $custom == false ]]; then blocks=64; fi
  # Positions, scheduler counts and page IDs use signed int32 buffers.
  positive_int32() {
    [[ $1 =~ ^[1-9][0-9]{0,9}$ ]] && (( $1 <= 2147483647 ))
  }
  for value in "$length" "$batch" "$seqs"; do
    positive_int32 "$value" || { echo "Expected a positive decimal token or sequence count" >&2; exit 2; }
  done
  (( batch >= seqs )) || { echo "QWEN4_MAX_NUM_BATCHED_TOKENS must cover QWEN4_MAX_NUM_SEQS" >&2; exit 2; }
  profile=(--max-model-len "$length" --max-num-batched-tokens "$batch")
  if [[ $blocks != auto ]]; then
    positive_int32 "$blocks" || { echo "Expected QWEN4_NUM_GPU_BLOCKS=auto or a positive integer" >&2; exit 2; }
    profile+=(--num-gpu-blocks-override "$blocks")
  fi
  case "$mode" in
    graph-mtp|eager-mtp)
      profile+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}')
      width=2 ;;
    graph|eager) width=1 ;;
    *) echo "QWEN4_MODE must be graph-mtp, graph, eager-mtp or eager" >&2; exit 2 ;;
  esac
  (( batch >= width && length >= width )) || { echo "MTP K=1 requires room for two tokens" >&2; exit 2; }
  if [[ $mode == graph* ]]; then
    # Capture a single request. Larger live batches run eager with per-request tables.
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
source scripts/internal/pins.sh
if [[ $profile_name == release ]]; then
  [[ $prefill != p101 ]] || { echo "P101 requires QWEN4_IMAGE=main" >&2; exit 2; }
fi
check_files "Overlay sources" . "$configs/overlay.sha256"
check_files "Kernel sources" . "$configs/kernels.sha256"
check_files "Model metadata" "$model" "$configs/model.sha256"
checks=(--size-only --tp "$tp")
if [[ $path == generic ]]; then checks+=(--max-model-len "$length"); fi
python3 scripts/internal/weights.py "$model" "${checks[@]}"
# Generate indices only after validating the degree against the pinned model.
devices=${QWEN4_DEVICES-$(seq -s, 0 "$((tp - 1))")}
if ! [[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | sort -u | wc -l) != "$tp" ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | wc -l) != "$tp" ]]; then
  echo "QWEN4_DEVICES must list exactly $tp distinct device indices" >&2
  exit 2
fi
if [[ $path == generic ]]; then
  echo "Experimental generic TP$tp: $mode, length=$length, batch=$batch, sequences=$seqs, blocks=$blocks. Check host RAM, idle devices and HCCL connectivity." >&2
fi
if [[ $profile_name == release ]]; then
  link=build/qwen4-release
  missing=
  if [[ ! -f $link/ascend/__init__.py || ! -s $link/ascend/__init__.py ]]; then
    missing=$link/ascend/__init__.py
  elif [[ $arch == arm64 && ! -e $link/arm64-artifacts-release.build && ! -L $link/arm64-artifacts-release.build ]]; then
    # Old release builds predate the native ARM64 inventory. Never synthesize
    # a record from unverified output or substitute a different image for it.
    missing=$link/arm64-artifacts-release.build
  fi
  if [[ -n $missing ]]; then
    echo "Missing or invalid $missing." >&2
    if [[ -e $link && ! -L $link ]]; then
      echo "$link is not a managed symlink. Move it aside and run scripts/prepare.sh again." >&2
      exit 1
    fi
    echo "Rebuilding release in a new directory from pinned sources (one attempt, no downloads)." >&2
    scripts/build.sh
  fi
  out=$(realpath -e "$link")
  python3 -B scripts/internal/release.py "$out/ascend"
  if [[ $arch == arm64 ]]; then
    select_built_snapshot "$out/arm64-artifacts-release.build"
  fi
else
  out=$(realpath -e build/qwen4-current)
fi
verify_outputs() {
  if [[ $arch == arm64 ]]; then
    python3 -B scripts/internal/artifacts.py "$out" "$1" "$child" || return 1
    echo "$out/arm64-${1##*/}"
  else
    check_files "Compiled artifacts ($profile_name/$arch)" "$out" "$1" || return 1
    echo "$1"
  fi
}
artifacts=$(verify_outputs "$template")
moe="$configs/moe.sha256"
if [[ $prefill == p101 ]]; then
  moe=$(verify_outputs "$moe") ||
    { echo "P101 requires a build with CANN_OPS_TRANSFORMER. See docs/deployment.md" >&2; exit 1; }
fi
check_pinned_image
mounts=(-v "$artifacts:/qwen4-artifacts.sha256:ro" -v "$moe:/qwen4-moe.sha256:ro"
        -v "$model:/models:ro" -v "$out/hc:/hc:ro"
        -v "$out/model.py:$vllm_pkg/models/qwen4_exp/amd/model.py:ro")
if [[ $profile_name == release ]]; then
  mounts+=(--mount "type=bind,src=$out/ascend,dst=$ascend_pkg,readonly")
fi
while read -r rel; do
  test -e "$PWD/$rel"
  mounts+=(-v "$PWD/$rel:$ascend_pkg/${rel#vllm_ascend/}:ro")
done < "$configs/mounts.txt"
# Mount only the GDN files covered by the checksum manifest.
while read -r digest rel; do
  case "$rel" in
    chunk_fwd_o_vllm/*|recurrent_gated_delta_rule_v310/*)
      mounts+=(-v "$out/$rel:$vendor/$rel:ro") ;;
  esac
done < "$template"
entry_sha=()
probe=()
if [[ $profile_name == release ]]; then
  verify_release_native "$out"
  digest=$(sha256sum < "$out/ascend/__init__.py")
  entry_sha=("${digest%% *}")
  probe=(--tmpfs /tmp:rw,size=128m --cpus="$(docker_cpu_limit 2)" --memory=2g --memory-swap=2g
         -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1)
fi
params=(--rm --pull=never --runtime=ascend --shm-size=16g --cpus="$(docker_cpu_limit 8)" --memory="${memory}g" --memory-swap="${memory}g"
        -e ASCEND_VISIBLE_DEVICES="$devices" -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1
        -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 -e OMP_NUM_THREADS=1 -e HOME=/tmp
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
        -e QWEN4_PATH="$path" -e QWEN4_TP="$tp" -e QWEN4_PREFILL="$prefill"
        -e QWEN4_PLE_INDICES="$ple_indices" -e QWEN4_PLE_LOOKUP="$ple_lookup"
        "${mounts[@]}")
if [[ $ple_indices == checkpoint ]]; then
  echo "Warning: using rounded PLE indices for historical comparisons. This changes lookup rows." >&2
fi
if [[ $path == tp2 ]]; then
  params+=(-e P29_BATCH=1)
else
  params+=(-e QWEN4_QSA="$qsa")
fi
args=(serve /models --port 8000 --tensor-parallel-size "$tp" --dtype float16
      "${profile[@]}"
      --no-async-scheduling --max-num-seqs "$seqs" --gpu-memory-utilization 0.92 --served-model-name qwen4
      --trust-remote-code --quantization ascend --language-model-only --no-enable-prefix-caching
      --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}')
# Check actual Python resolution with all binds in place before allowing the
# Ascend runtime, including when the operator starts without a prior --check.
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -e HOME=/tmp "${probe[@]}" "${mounts[@]}" \
  -v "$PWD/scripts/internal/layout.py:/layout.py:ro" --entrypoint python3 "$image" \
  -BP /layout.py check "$vllm_pkg" "$ascend_pkg" "$profile_name" "${entry_sha[@]}"
if [[ ${2:-} == --check ]]; then
  docker image inspect "$image" --format '{{.Id}}'
  echo "Local files checked. No devices started."
  exit
fi
exec docker run "${params[@]}" --name qwen4-310p -p 127.0.0.1:8000:8000 \
  --stop-timeout 60 --entrypoint vllm "$image" "${args[@]}" --host 0.0.0.0
