#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# != 1 || -z $1 || ( $1 == -* && $1 != --image-only && $1 != --image-ref ) ]]; then
  echo "Usage: $0 --image-ref | --image-only | MODEL_DIR" >&2
  exit 2
fi
if [[ $1 != --image-only && $1 != --image-ref ]]; then
  model=$(realpath -e -- "$1")
fi
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
if [[ $1 == --image-ref ]]; then echo "$image_ref"; exit 0; fi
runtimes=$(docker info --format '{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}')
for runtime in runc ascend; do
  grep -Fxq "$runtime" <<< "$runtimes" || { echo "Missing Docker runtime: $runtime" >&2; exit 1; }
done
check_pinned_image
echo "Image and upstream revisions OK"
if [[ $1 == --image-only ]]; then exit 0; fi
sums="$PWD/configs/model.sha256"
(cd "$model" && sha256sum --strict --quiet -c "$sums")
python3 scripts/internal/weights.py "$model"
scripts/build.sh
scripts/check_cpu.sh
scripts/serve.sh "$model" --check
echo "Preparation passed. Confirm all selected chips are idle before running scripts/serve.sh."
