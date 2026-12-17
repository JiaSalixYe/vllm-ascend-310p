# SPDX-License-Identifier: Apache-2.0
# Sourced from the repository root. Bootstrap without installing TOML on the host.
case "$(uname -s)/$(uname -m)" in
  Linux/x86_64|Linux/amd64) arch=amd64 ;;
  Linux/aarch64|Linux/arm64) arch=arm64 ;;
  *) echo "Expected Linux on x86_64 or aarch64, found $(uname -sm)" >&2; exit 1 ;;
esac
# Keep image inspection and every Docker invocation on the native platform.
export DOCKER_DEFAULT_PLATFORM="linux/$arch"
profile_name=${QWEN4_IMAGE-main}
case "$profile_name" in
  main) index_key=image_id; child_key=${arch}_manifest; template="$PWD/configs/artifacts.sha256" ;;
  release) index_key=index; child_key=$arch; template="$PWD/configs/artifacts-release.sha256" ;;
  *) echo "QWEN4_IMAGE must be main or release" >&2; exit 2 ;;
esac
index=$(awk -F'"' -v key="$index_key" '$1 ~ ("^" key " *=") {print $2}' versions.toml)
child=$(awk -F'"' -v key="$child_key" '$1 ~ ("^" key " *=") {print $2}' versions.toml)
registry=$(awk -F'"' '/^repository *=/ {print $2}' versions.toml)
[[ $index =~ ^sha256:[0-9a-f]{64}$ && $child =~ ^sha256:[0-9a-f]{64}$ && -n $registry ]] ||
  { echo "Invalid $arch Docker pins in versions.toml" >&2; exit 1; }
image_ref="$registry@$child"

check_pinned_image() {
  # A multi-platform index may be present with just the wrong child loaded.
  for image in "$image_ref" "$registry@$index" "$child" "$index"; do
    if [[ $(docker image inspect "$image" --format '{{.Os}}/{{.Architecture}}' 2>/dev/null) == "linux/$arch" ]]; then
      break
    fi
    image=
  done
  if [[ -z $image ]]; then
    echo "Check Docker access and load the native linux/$arch image $image_ref. See docs/deployment.md" >&2
    exit 1
  fi
  # Keep the image's PYTHONPATH, matching the CLI. -P excludes the probe's directory.
  local result
  local -a paths
  result=$(docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges -e HOME=/tmp -v "$PWD/versions.toml:/versions.toml:ro" \
    -v "$template:/pinned-artifacts.sha256:ro" -v "$PWD/scripts/internal/layout.py:/layout.py:ro" --entrypoint python3 "$image" \
    -BP /layout.py discover "$profile_name" "$arch" "$image") || return 1
  mapfile -t paths <<< "$result"
  if [[ ${#paths[@]} != 4 || ${paths[0]} != /*/vllm || ${paths[1]} != /*/vllm_ascend ||
        ${paths[2]} != /*/csrc/build ||
        ${paths[3]} != "${paths[1]}"/_cann_ops_custom/*/kernel/ascend310p || $result == *:* ]]; then
    echo "Invalid package paths returned by the image probe" >&2
    return 1
  fi
  vllm_pkg=${paths[0]}
  ascend_pkg=${paths[1]}
  ascend_build=${paths[2]}
  vendor=${paths[3]}
}

check_files() {
  local label=$1 root=$2 manifest=$3
  # verify_outputs captures stdout to obtain the selected manifest path.
  (cd "$root" && sha256sum --strict --quiet -c "$manifest") >&2 || {
    echo "$label: checksum failed (${manifest##*/}). Check the files listed above before continuing." >&2
    return 1
  }
}
