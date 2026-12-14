# SPDX-License-Identifier: Apache-2.0
"""Match the known W8A8 snapshot without contacting a model hub."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--size-only", action="store_true")
args = parser.parse_args()
manifest = Path(__file__).resolve().parents[2] / "configs/weights.tsv"
rows = manifest.read_text().splitlines()
if len(rows) != 21:
    raise SystemExit("Expected 21 entries in weights.tsv")
for n, row in enumerate(rows, 1):
    name, size, expected = row.split()
    if name != f"quant_model_weights-{n:05d}-of-00021.safetensors":
        raise SystemExit(f"Unexpected shard name at row {n}")
    path = args.model / name
    if not path.is_file() or path.stat().st_size != int(size):
        raise SystemExit(f"Missing or wrong size: {name}")
    if not args.size_only:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
        print(f"Verified shard {n}/21", flush=True)
