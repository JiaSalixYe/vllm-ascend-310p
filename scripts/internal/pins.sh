# SPDX-License-Identifier: Apache-2.0
# Sourced from the repository root. Bootstrap without installing TOML on the host.
index=$(awk -F'"' '/^image_id *=/ {print $2}' versions.toml)
platform=$(awk -F'"' '/^amd64_manifest *=/ {print $2}' versions.toml)
registry=$(awk -F'"' '/^repository *=/ {print $2}' versions.toml)
[[ $index =~ ^sha256:[0-9a-f]{64}$ && $platform =~ ^sha256:[0-9a-f]{64}$ && -n $registry ]] ||
  { echo "Invalid Docker pins in versions.toml" >&2; exit 1; }
# The local ID may be a config digest on classic Docker. Resolve by RepoDigest first.
for image in "$registry@$index" "$registry@$platform" "$index" "$platform"; do
  if docker image inspect "$image" >/dev/null 2>&1; then
    break
  fi
  image=
done
if [[ -z $image ]]; then
  echo "Check Docker access and load the pinned image. See docs/deployment.md" >&2
  exit 1
fi
docker run -i --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -v "$PWD/versions.toml:/versions.toml:ro" \
  --entrypoint python3 "$image" -IB - "$image" <<'PY'
import subprocess
import sys
import tomllib

with open("/versions.toml", "rb") as f:
    pins = tomllib.load(f)
docker = pins["docker"]
digests = (docker["image_id"], docker["amd64_manifest"])
if sys.argv[1] not in (*digests, *(docker["repository"] + "@" + d for d in digests)):
    sys.exit("Docker image ID mismatch")
for name in ("vllm-ascend", "vllm"):
    path = "/vllm-workspace/" + name
    actual = subprocess.check_output(
        ["git", "-C", path, "-c", "safe.directory=" + path, "rev-parse", "HEAD"], text=True
    ).strip()
    expected = pins[name]["commit"]
    if actual != expected:
        sys.exit(f"{name}: expected {expected}, found {actual}")
    print(name, actual, file=sys.stderr)
PY
