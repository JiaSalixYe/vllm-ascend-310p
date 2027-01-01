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
fast=${QWEN4_GENERIC_FAST-0}
[[ $fast == 0 || $fast == 1 ]] || { echo "QWEN4_GENERIC_FAST must be 0 or 1" >&2; exit 2; }
if [[ $fast == 1 ]]; then
  [[ $path == auto || $path == generic ]] ||
    { echo "QWEN4_GENERIC_FAST requires QWEN4_PATH=generic or auto" >&2; exit 2; }
  path=generic
  # Assign only absent options. Empty or invalid values still go through validation.
  : "${QWEN4_PLE_LOOKUP=window}" "${QWEN4_QSA=pipe}" "${QWEN4_QSA_METADATA=device}"
  : "${QWEN4_HC=fused}" "${QWEN4_GDN_ALIGN=tail}" "${QWEN4_MAX_NUM_BATCHED_TOKENS=2048}"
fi
mtp_k=${QWEN4_MTP_K-1}
batch_mode=${QWEN4_BATCH_MODE-native}
ep=${QWEN4_EP-0}
[[ $ep == 0 || $ep == 1 ]] || { echo "QWEN4_EP must be 0 or 1" >&2; exit 2; }
prefix=${QWEN4_PREFIX_CACHING-0}
case "$prefix" in
  0) prefix_arg=--no-enable-prefix-caching ;;
  1) prefix_arg=--enable-prefix-caching ;;
  *) echo "QWEN4_PREFIX_CACHING must be 0 or 1" >&2; exit 2 ;;
esac
case "$batch_mode" in
  native|stable|replay) ;;
  *) echo "QWEN4_BATCH_MODE must be native, stable or replay" >&2; exit 2 ;;
esac
# The 310P recurrent kernel has eight verification slots including the target.
[[ $mtp_k =~ ^[1-7]$ ]] || { echo "QWEN4_MTP_K must be 1 to 7" >&2; exit 2; }
custom=false
if [[ -v QWEN4_MAX_MODEL_LEN || -v QWEN4_MAX_NUM_BATCHED_TOKENS ||
      -v QWEN4_MAX_NUM_SEQS || -v QWEN4_NUM_GPU_BLOCKS ]]; then
  custom=true
fi
if [[ $path == auto ]]; then
  if [[ $tp == 2 && $custom == false && $mtp_k == 1 && $batch_mode == native && $ep == 0 && $prefix == 0 ]]; then
    path=tp2
  else
    path=generic
  fi
fi
seqs=${QWEN4_MAX_NUM_SEQS-1}
hybrid=${QWEN4_HYBRID-0}
[[ $hybrid == 0 || $hybrid == 1 ]] || { echo "QWEN4_HYBRID must be 0 or 1" >&2; exit 2; }
if [[ $hybrid == 1 ]]; then
  [[ $path == tp2 && $tp == 2 && ${QWEN4_PREFILL-p96} == p96 ]] ||
    { echo "QWEN4_HYBRID requires TP2 P96" >&2; exit 2; }
  cache_mib=${QWEN4_PLE_CACHE_MIB-64}
  short_graph=${QWEN4_SHORT_GRAPH-1}
  shared_slots=${QWEN4_QSA_SHARED_SLOTS-0}
  qsa_buckets=${QWEN4_QSA_BUCKETS-}
  draft_reduce=${QWEN4_TP2_DRAFT_REDUCE-0}
  [[ $shared_slots =~ ^[01]$ && $draft_reduce =~ ^[01]$ ]] ||
    { echo "QWEN4_QSA_SHARED_SLOTS and QWEN4_TP2_DRAFT_REDUCE must be 0 or 1" >&2; exit 2; }
  case "$qsa_buckets" in
    ""|16384|65536|131072|16384,65536|16384,131072|65536,131072) ;;
    *) echo "QWEN4_QSA_BUCKETS expects up to two increasing limits from 16384,65536,131072" >&2; exit 2 ;;
  esac
  [[ $short_graph == 1 || ( -z $qsa_buckets && $shared_slots == 0 ) ]] ||
    { echo "QSA buckets and shared slots require QWEN4_SHORT_GRAPH=1" >&2; exit 2; }
  [[ $cache_mib =~ ^(0|[1-9][0-9]{0,2})$ && $cache_mib -le 512 ]] ||
    { echo "QWEN4_PLE_CACHE_MIB must be 0..512" >&2; exit 2; }
  [[ $short_graph == 0 || $short_graph == 1 ]] ||
    { echo "QWEN4_SHORT_GRAPH must be 0 or 1" >&2; exit 2; }
  case "${QWEN4_HYBRID_CONTEXT-393216}" in
    262144) tp2_len=262145; tp2_blocks=240 ;;
    393216) tp2_len=393217; tp2_blocks=354 ;;
    *) echo "QWEN4_HYBRID_CONTEXT must be 262144 or 393216" >&2; exit 2 ;;
  esac
else
  tp2_len=262145
  tp2_blocks=240
  if [[ -v QWEN4_PLE_CACHE_MIB || -v QWEN4_SHORT_GRAPH || -v QWEN4_HYBRID_CONTEXT ||
        -v QWEN4_QSA_BUCKETS || -v QWEN4_QSA_SHARED_SLOTS || -v QWEN4_TP2_DRAFT_REDUCE ]]; then
    echo "Hybrid options require QWEN4_HYBRID=1" >&2; exit 2
  fi
fi
ple_indices=${QWEN4_PLE_INDICES-exact}
[[ $ple_indices == checkpoint || $ple_indices == exact ]] ||
  { echo "QWEN4_PLE_INDICES must be checkpoint or exact" >&2; exit 2; }
ple_lookup=${QWEN4_PLE_LOOKUP-prefetch}
case "$ple_lookup" in
  legacy|mapped|prefetch|window) ;;
  direct) [[ $hybrid == 1 ]] || { echo "Direct PLE requires QWEN4_HYBRID=1" >&2; exit 2; } ;;
  *) echo "QWEN4_PLE_LOOKUP must be legacy, mapped, prefetch, window or direct" >&2; exit 2 ;;
esac
qsa_metadata=${QWEN4_QSA_METADATA-native}
[[ $qsa_metadata == native || ( $qsa_metadata == device && $path == generic ) ]] ||
  { echo "QWEN4_QSA_METADATA must be native or device (device requires the generic path)" >&2; exit 2; }
# EP must not inherit MTP implicitly. The draft uses a different expert
# implementation and needs its own hardware validation.
default_mode=graph-mtp
if [[ $ep == 1 ]]; then default_mode=graph; fi
mode=${QWEN4_MODE-$default_mode}
# Resolve the legacy eager alias before validating any graph-only options.
if [[ $path == generic && ${QWEN4_PREFILL-} == eager ]]; then
  mode=${QWEN4_MODE-eager}
  [[ $mode == eager ]] || { echo "Unset QWEN4_PREFILL before choosing a mode" >&2; exit 2; }
fi
if [[ $ep == 1 && $mode == *-mtp ]]; then
  echo "EP + MTP is disabled pending hardware validation. Use QWEN4_MODE=graph or eager with EP, or disable QWEN4_EP." >&2
  exit 2
fi
mtp_argmax=${QWEN4_MTP_ARGMAX-full}
case "$mtp_argmax" in
  full) ;;
  local)
    [[ $path == generic && ${QWEN4_PREFILL-} != eager && ( $mode == graph-mtp || $mode == eager-mtp ) ]] ||
      { echo "Local draft argmax requires generic MTP" >&2; exit 2; } ;;
  *) echo "QWEN4_MTP_ARGMAX must be full or local" >&2; exit 2 ;;
esac
if [[ $fast == 1 && $mode == graph-mtp && $mtp_k == 1 ]]; then
  : "${QWEN4_MTP_QSA=batch}"
  # Short contexts cannot capture the sparse draft graph.
  length=${QWEN4_MAX_MODEL_LEN-9216}
  if [[ $length =~ ^[1-9][0-9]{0,9}$ ]] && (( length > 2048 )); then
    : "${QWEN4_MTP_DRAFT=graph}"
    if [[ $seqs != 1 ]]; then batch_mode=${QWEN4_BATCH_MODE-replay}; fi
  fi
fi
mtp_draft=${QWEN4_MTP_DRAFT-eager}
prepare_default=host
if (( mtp_k > 1 )); then prepare_default=npu; fi
case "$mtp_draft" in
  eager) ;;
  graph)
    [[ $path == generic && $mode == graph-mtp ]] ||
      { echo "Draft graphs require generic graph-mtp" >&2; exit 2; }
    if [[ $mtp_k != 1 ]]; then
      [[ ${QWEN4_MTP_PREPARE-npu} == npu ]] ||
        { echo "Multi-step draft graphs require QWEN4_MTP_PREPARE=npu" >&2; exit 2; }
    fi ;;
  *) echo "QWEN4_MTP_DRAFT must be eager or graph" >&2; exit 2 ;;
esac
mtp_prepare=${QWEN4_MTP_PREPARE-$prepare_default}
case "$mtp_prepare" in
  host) ;;
  npu)
    [[ $path == generic && $mtp_k != 1 && ( $mode == graph-mtp || $mode == eager-mtp ) ]] ||
      { echo "NPU draft preparation requires generic MTP K>=2" >&2; exit 2; } ;;
  *) echo "QWEN4_MTP_PREPARE must be host or npu" >&2; exit 2 ;;
esac
mtp_router=${QWEN4_MTP_ROUTER-padded}
case "$mtp_router" in
  padded) ;;
  rowwise)
    [[ $path == generic && $mode == graph-mtp && $mtp_k != 1 ]] ||
      { echo "The rowwise MTP router requires generic graph-mtp with QWEN4_MTP_K>=2" >&2; exit 2; } ;;
  *) echo "QWEN4_MTP_ROUTER must be padded or rowwise" >&2; exit 2 ;;
esac
align=${QWEN4_GDN_ALIGN-0}
[[ $align == 0 || ( ( $align == 1 || $align == tail ) && $path == generic ) ]] ||
  { echo "QWEN4_GDN_ALIGN must be 0, 1 or tail (1 and tail require the generic path)" >&2; exit 2; }
mtp_qsa=${QWEN4_MTP_QSA-serial}
case "$mtp_qsa" in
  serial) ;;
  batch)
    [[ $path == generic && $mode == graph-mtp ]] ||
      { echo "Batched QSA verification requires generic graph-mtp" >&2; exit 2; } ;;
  *) echo "QWEN4_MTP_QSA must be serial or batch" >&2; exit 2 ;;
esac
gdn_tail=${QWEN4_GDN_TAIL-0}
case "$gdn_tail" in
  0) ;;
  1)
    [[ $path == generic && ${QWEN4_HC-torch} == fused && $batch_mode != native ]] ||
      { echo "QWEN4_GDN_TAIL=1 requires generic, QWEN4_HC=fused and QWEN4_BATCH_MODE=stable or replay" >&2; exit 2; } ;;
  *) echo "QWEN4_GDN_TAIL must be 0 or 1" >&2; exit 2 ;;
esac
memory=18
if [[ $path == tp2 && $tp == 2 ]]; then
  [[ ! -v QWEN4_HC ]] || { echo "Set QWEN4_PATH=generic to configure QWEN4_HC" >&2; exit 2; }
  [[ $mtp_k == 1 ]] || { echo "Use QWEN4_PATH=generic for MTP K>1" >&2; exit 2; }
  [[ $batch_mode == native ]] || { echo "Stable batches require QWEN4_PATH=generic" >&2; exit 2; }
  [[ $ep == 0 ]] || { echo "Expert parallelism requires QWEN4_PATH=generic" >&2; exit 2; }
  [[ $prefix == 0 ]] || { echo "Prefix caching requires QWEN4_PATH=generic" >&2; exit 2; }
  [[ $custom == false ]] || { echo "Unset the scheduling overrides or use QWEN4_PATH=generic" >&2; exit 2; }
  [[ $mode == graph-mtp ]] || { echo "Use QWEN4_PATH=generic to change the decode mode" >&2; exit 2; }
  prefill=${QWEN4_PREFILL-p96}
  case "$prefill" in
    p96|p96-base|p101) ;;
    *) echo "TP2 requires QWEN4_PREFILL=p96, p96-base or p101" >&2; exit 2 ;;
  esac
  tp2_spec='{"method":"mtp","num_speculative_tokens":1}'
  if [[ $hybrid == 1 && $draft_reduce == 1 ]]; then
    tp2_spec='{"method":"mtp","num_speculative_tokens":1,"use_local_argmax_reduction":true}'
  fi
  profile=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2]}'
           --speculative-config "$tp2_spec"
           --num-gpu-blocks-override "$tp2_blocks" --max-model-len "$tp2_len" --max-num-batched-tokens 4096)
elif [[ $path == generic ]]; then
  hc=${QWEN4_HC-torch}
  [[ $hc == torch || $hc == fused ]] || { echo "QWEN4_HC must be torch or fused" >&2; exit 2; }
  qsa=${QWEN4_QSA-auto}
  case "$qsa" in
    auto|local|pipe) ;;
    *) echo "QWEN4_QSA must be auto, local or pipe" >&2; exit 2 ;;
  esac
  prefill=${QWEN4_PREFILL-generic}
  case "$prefill" in
    generic) ;;
    eager) ;;
    *) echo "Unset QWEN4_PREFILL for the generic path" >&2; exit 2 ;;
  esac
  memory=${QWEN4_HOST_MEMORY_GIB-18}
  [[ $memory =~ ^[1-9][0-9]*$ ]] || { echo "Invalid QWEN4_HOST_MEMORY_GIB" >&2; exit 2; }
  length=${QWEN4_MAX_MODEL_LEN-9216}
  batch=${QWEN4_MAX_NUM_BATCHED_TOKENS-256}
  # The legacy 64-block budget may not fit the extra recurrent pages for
  # multiple drafts or prefix checkpoints. Let the planner size these too.
  blocks=${QWEN4_NUM_GPU_BLOCKS-auto}
  if [[ $custom == false && $mtp_k == 1 && $prefix == 0 ]]; then blocks=64; fi
  # Positions, scheduler counts and page IDs use signed int32 buffers.
  positive_int32() {
    [[ $1 =~ ^[1-9][0-9]{0,9}$ ]] && (( $1 <= 2147483647 ))
  }
  for value in "$length" "$batch" "$seqs"; do
    positive_int32 "$value" || { echo "Expected a positive decimal token or sequence count" >&2; exit 2; }
  done
  (( batch >= seqs )) || { echo "QWEN4_MAX_NUM_BATCHED_TOKENS must cover QWEN4_MAX_NUM_SEQS" >&2; exit 2; }
  if [[ $mtp_draft == graph ]] && (( length <= 2048 )); then
    echo "Draft graphs need a QSA context larger than 2048 tokens" >&2
    exit 2
  fi
  profile=(--max-model-len "$length" --max-num-batched-tokens "$batch")
  if [[ $ep == 1 ]]; then profile+=(--enable-expert-parallel); fi
  if [[ $align == 1 ]]; then
    profile+=(--scheduler-cls vllm_ascend._310p.models.qwen4_exp.scheduler.AlignedPrefillScheduler)
  elif [[ $align == tail ]]; then
    profile+=(--scheduler-cls vllm_ascend._310p.models.qwen4_exp.scheduler.TailAlignedPrefillScheduler)
  elif [[ $prefix == 1 || ( $mode == *-mtp && $seqs != 1 ) ]]; then
    profile+=(--scheduler-cls vllm_ascend._310p.models.qwen4_exp.scheduler.UnpaddedPrefillScheduler)
  fi
  if [[ $blocks != auto ]]; then
    positive_int32 "$blocks" || { echo "Expected QWEN4_NUM_GPU_BLOCKS=auto or a positive integer" >&2; exit 2; }
    profile+=(--num-gpu-blocks-override "$blocks")
  fi
  case "$mode" in
    graph-mtp|eager-mtp)
      extra=
      if [[ $mtp_argmax == local ]]; then extra=',"use_local_argmax_reduction":true'; fi
      profile+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp_k$extra}")
      width=$((mtp_k + 1)) ;;
    graph|eager)
      [[ ! -v QWEN4_MTP_K ]] || { echo "QWEN4_MTP_K requires an MTP mode" >&2; exit 2; }
      width=1 ;;
    *) echo "QWEN4_MODE must be graph-mtp, graph, eager-mtp or eager" >&2; exit 2 ;;
  esac
  (( batch >= width && length >= width )) || { echo "MTP K=$mtp_k requires room for $width tokens" >&2; exit 2; }
  if [[ $mode == graph* ]]; then
    # Capture a single request. Larger live batches run eager with per-request tables.
    # With no drafts, torch.compile specializes the backbone to the one-row
    # capture and reuses its fixed view for prefill. Keep ACLGraph independent.
    compile_mode=
    if [[ $mode == graph ]]; then compile_mode='"mode":0,'; fi
    profile+=(--compilation-config "{${compile_mode}\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$width]}")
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
if [[ $ep == 1 ]]; then checks+=(--ep); fi
if [[ $path == generic ]]; then checks+=(--max-model-len "$length"); fi
if [[ $hybrid == 1 ]]; then checks+=(--max-model-len "$tp2_len"); fi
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
  if [[ $fast == 1 ]]; then
    echo "Generic fast preset: PLE=$ple_lookup QSA=$qsa metadata=$qsa_metadata HC=$hc GDN=$align batch_mode=$batch_mode draft=$mtp_draft verify=$mtp_qsa" >&2
  fi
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
if [[ ! -s $out/hc/steady.o ]]; then
  echo 'Missing hc/steady.o. After updating, run ./scripts/prepare.sh "$MODEL_DIR" again.' >&2
  exit 1
fi
artifacts=$(verify_outputs "$template")
moe="$configs/moe.sha256"
if [[ $prefill == p101 ]]; then
  moe=$(verify_outputs "$moe") ||
    { echo "P101 requires a build with CANN_OPS_TRANSFORMER. See docs/deployment.md" >&2; exit 1; }
fi
check_pinned_image
if [[ $ple_lookup == direct ]]; then
  # 使用服务镜像的原生编译器构建主机读表库，不需要 NPU 设备或额外的第三方库。
  ple_src="$PWD/vllm_ascend/_310p/models/qwen4_exp/ple_ssd.c"
  ple_build=$(mktemp -d "$PWD/build/ple-ssd.XXXXXXXX")
  docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=64m \
    -v "$ple_src:/ple_ssd.c:ro" -v "$ple_build:/out" --entrypoint gcc "$image" \
    -std=c11 -Wall -Wextra -Werror -O3 -fPIC -shared /ple_ssd.c -o /out/ple_ssd.so
  test -s "$ple_build/ple_ssd.so"
  mv -f "$ple_build/ple_ssd.so" "$PWD/build/ple_ssd.so"
  rmdir "$ple_build"
fi
mounts=(-v "$artifacts:/qwen4-artifacts.sha256:ro" -v "$moe:/qwen4-moe.sha256:ro"
        -v "$model:/models:ro" -v "$out/hc:/hc:ro"
        -v "$out/model.py:$vllm_pkg/models/qwen4_exp/amd/model.py:ro")
if [[ $profile_name == release ]]; then
  mounts+=(--mount "type=bind,src=$out/ascend,dst=$ascend_pkg,readonly")
fi
while read -r rel; do
  # Keep the image's original dispatcher on both non-EP paths.
  if [[ $ep == 0 && $rel == vllm_ascend/_310p/fused_moe/token_dispatcher.py ]]; then continue; fi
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
layout_args=("${entry_sha[@]}")
if [[ $ep == 1 ]]; then
  # Validate the files the container sees, including nested release binds.
  probe+=(-v "$configs/overlay.sha256:/qwen4-ep.sha256:ro")
  layout_args+=(--ep)
fi
params=(--rm --pull=never --runtime=ascend --shm-size=16g --cpus="$(docker_cpu_limit 8)"
        --memory="${memory}g" --memory-swap="${memory}g"
        -e ASCEND_VISIBLE_DEVICES="$devices" -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1
        -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 -e OMP_NUM_THREADS=1 -e HOME=/tmp
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
        -e QWEN4_PATH="$path" -e QWEN4_TP="$tp" -e QWEN4_PREFILL="$prefill"
        -e QWEN4_PLE_INDICES="$ple_indices" -e QWEN4_PLE_LOOKUP="$ple_lookup"
        "${mounts[@]}")
if [[ $ple_lookup == direct ]]; then
  params+=(-v "$PWD/build/ple_ssd.so:/ple_ssd.so:ro")
fi
if [[ $ple_indices == checkpoint ]]; then
  echo "Warning: using rounded PLE indices for historical comparisons. This changes lookup rows." >&2
fi
if [[ $path == tp2 ]]; then
  params+=(-e P29_BATCH=1)
  if [[ $hybrid == 1 ]]; then
    echo "Hybrid TP2: slots=$tp2_len blocks=$tp2_blocks PLE=$cache_mib MiB/rank short_graph=$short_graph" >&2
    params+=(-e VLLM_310P_HYBRID=1 -e VLLM_310P_PLE_CACHE_MIB="$cache_mib"
             -e VLLM_310P_SHORT_GRAPH="$short_graph")
    if [[ -n $qsa_buckets ]]; then params+=(-e QWEN4_QSA_BUCKETS="$qsa_buckets"); fi
    if [[ $shared_slots == 1 ]]; then params+=(-e QWEN4_QSA_SHARED_SLOTS=1); fi
    if [[ $draft_reduce == 1 ]]; then params+=(-e QWEN4_TP2_DRAFT_REDUCE=1); fi
  fi
else
  params+=(-e QWEN4_QSA="$qsa")
  if [[ $hc == fused ]]; then
    params+=(-e QWEN4_HC=fused -e P29_BATCH=1)
  fi
  if [[ $gdn_tail == 1 ]]; then
    params+=(-e QWEN4_GDN_TAIL=1)
  fi
  if [[ $qsa_metadata == device ]]; then
    params+=(-e QWEN4_QSA_METADATA=device)
  fi
  if [[ $batch_mode != native ]]; then
    params+=(-e QWEN4_BATCH_MODE="$batch_mode")
  fi
  if [[ $mtp_draft == graph ]]; then
    params+=(-e QWEN4_MTP_DRAFT=graph)
  fi
  if [[ $mtp_prepare == npu ]]; then
    params+=(-e QWEN4_MTP_PREPARE=npu)
  fi
  if [[ $mode == graph-mtp && $mtp_k != 1 ]]; then
    params+=(-e QWEN4_MTP_ROUTER="$mtp_router" -e QWEN4_MTP_K="$mtp_k")
  fi
  if [[ $mode == graph-mtp && ( $mtp_k != 1 || $mtp_qsa == batch ) ]]; then
    params+=(-e QWEN4_MTP_QSA="$mtp_qsa")
  fi
fi
args=(serve /models --port 8000 --tensor-parallel-size "$tp" --dtype float16
      "${profile[@]}"
      --no-async-scheduling --max-num-seqs "$seqs" --gpu-memory-utilization 0.92 --served-model-name qwen4
      --trust-remote-code --quantization ascend --language-model-only "$prefix_arg"
      --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}')
# Check actual Python resolution with all binds in place before allowing the
# Ascend runtime, including when the operator starts without a prior --check.
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -e HOME=/tmp "${probe[@]}" "${mounts[@]}" \
  -v "$PWD/scripts/internal/layout.py:/layout.py:ro" --entrypoint python3 "$image" \
  -BP /layout.py check "$vllm_pkg" "$ascend_pkg" "$profile_name" "${layout_args[@]}"
if [[ ${2:-} == --check ]]; then
  docker image inspect "$image" --format '{{.Id}}'
  echo "Local files checked. No devices started."
  exit
fi
exec docker run "${params[@]}" --name qwen4-310p -p 127.0.0.1:8000:8000 \
  --stop-timeout 60 --entrypoint vllm "$image" "${args[@]}" --host 0.0.0.0
