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
  main) index_key=image_id; child_key=${arch}_manifest ;;
  release) index_key=index; child_key=$arch ;;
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
  docker run -i --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -v "$PWD/versions.toml:/versions.toml:ro" \
  --entrypoint python3 "$image" -IB - "$image" "$profile_name" "$arch" <<'PY'
import subprocess
import sys
import tomllib

with open("/versions.toml", "rb") as f:
    pins = tomllib.load(f)
docker = pins["docker"]
release = sys.argv[2] == "release"
arch = sys.argv[3]
digests = ((pins["release"]["index"], pins["release"][arch]) if release
           else (docker["image_id"], docker[f"{arch}_manifest"]))
if sys.argv[1] not in (*digests, *(docker["repository"] + "@" + d for d in digests)):
    sys.exit("Docker image ID mismatch")
for name in ("vllm-ascend", "vllm"):
    path = "/vllm-workspace/" + name
    actual = subprocess.check_output(
        ["git", "-C", path, "-c", "safe.directory=" + path, "rev-parse", "HEAD"], text=True
    ).strip()
    expected = pins["release"]["ascend_commit"] if release and name == "vllm-ascend" else pins[name]["commit"]
    if actual != expected:
        sys.exit(f"{name}: expected {expected}, found {actual}")
    print(name, actual, file=sys.stderr)
PY
}
