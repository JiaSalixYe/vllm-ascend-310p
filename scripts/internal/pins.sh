# SPDX-License-Identifier: Apache-2.0
# Sourced from the repository root. Bootstrap without installing TOML on the host.
image=$(awk -F'"' '/^image_id *=/ {print $2}' versions.toml)
[[ $image =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "Invalid image_id in versions.toml" >&2; exit 1; }
docker run -i --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -v "$PWD/versions.toml:/versions.toml:ro" \
  --entrypoint python3 "$image" -IB - "$image" <<'PY'
import subprocess
import sys
import tomllib

with open("/versions.toml", "rb") as f:
    pins = tomllib.load(f)
if pins["docker"]["image_id"] != sys.argv[1]:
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
