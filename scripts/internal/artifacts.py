# SPDX-License-Identifier: Apache-2.0
"""Use the repository's file list even when a native CANN compiler emits different bytes."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 只有这些内核更换了实现。AMD64 其余目标仍须与上游逐字节一致。
REBUILT = frozenset({
    "hc/hc4.o", "hc/batch_gate.o", "hc/square.o", "hc/row80.o", "hc/conv66.o",
    "hc/score83.o", "hc/steady.o", "hc/up100.o",
    "chunk_fwd_o_vllm/ChunkFwdOVllm_18ccd6fd68d0f13e24d81b6b45b8ea53.o",
})


def native_inventory(root, template, arch):
    if arch not in ("arm64", "amd64"):
        raise ValueError(f"unknown native architecture: {arch}")
    lines = []
    pinned = {name: sha for sha, name in (line.split() for line in template.read_text().splitlines())}
    for rel, expected in pinned.items():
        path = root / rel
        if not path.is_file() or path.resolve() != root.resolve() / rel:
            raise ValueError(f"missing or redirected artifact: {rel}")
        actual = digest(path)
        obj = path.with_suffix(".o").relative_to(root).as_posix()
        if arch == "amd64" and obj not in REBUILT and actual != expected:
            raise ValueError(f"{rel}: expected {expected}, found {actual}")
        if path.suffix == ".o":
            # 这两个内核的紧凑输出需要新接口，旧版本会越界写入或不写入。
            if rel in ("hc/square.o", "hc/row80.o") and actual == expected:
                raise ValueError(f"{rel}: old HC kernel, rebuild with the current sources")
            # ELF64 little-endian ET_EXEC for Ascend AiCore, not host machine code.
            header = path.read_bytes()[:20]
            if header[:7] != b"\x7fELF\x02\x01\x01" or header[16:] != b"\x02\x00\x29\x10":
                raise ValueError(f"{rel}: invalid AiCore ELF header")
        elif path.suffix == ".json":
            try:
                meta = json.loads(path.read_text())
            except ValueError as error:
                raise ValueError(f"{rel}: invalid GDN JSON") from error
            if not isinstance(meta, dict):
                raise ValueError(f"{rel}: expected a GDN JSON object")
            if (meta.get("binFileName") != path.stem or meta.get("binFileSuffix") != ".o"
                    or meta.get("filePath") != f"ascend310p/bin/{rel}"
                    or meta.get("sha256") != digest(path.with_suffix(".o"))):
                raise ValueError(f"{rel}: GDN metadata does not match kernel {path.with_suffix('.o').name}")
            # Permit only a different binary digest, preserving the pinned GDN
            # interface, tiling, workspace sizes and entry point.
            meta["sha256"] = pinned[obj]
            normalized = json.dumps(meta, sort_keys=True).encode()
            if hashlib.sha256(normalized).hexdigest() != expected:
                raise ValueError(f"{rel}: unexpected GDN metadata")
        elif actual != expected:
            raise ValueError(f"{rel}: expected {expected}, found {actual}")
        lines.append(f"{actual}  {rel}\n")
    return "".join(lines)


def verify_native(root, template, image, arch, *, create=False):
    # The local manifest is a reproducibility record, not an upstream signature.
    # Bind it to the pinned image, source hashes and exact repository file list.
    context = image + digest(template.parent / "kernels.sha256") + digest(template) + arch
    artifact = root / (arch + "-" + template.name)
    record = artifact.with_suffix(".build")
    contents = native_inventory(root, template, arch)
    if create:
        artifact.write_text(contents)
        record.write_text(context + "\n")
        return
    if (not record.is_file() or record.is_symlink() or record.read_text() != context + "\n"
            or not artifact.is_file() or artifact.is_symlink()):
        raise ValueError(f"{template.name}: missing or stale {arch} build record. Rebuild on this machine")
    saved = artifact.read_text()
    if saved != contents:
        changed = [line.split()[1] for line in contents.splitlines() if line not in saved.splitlines()]
        raise ValueError(f"{artifact.name}: {arch} build mismatch: {', '.join(changed) or 'file list'}")


if __name__ == "__main__":
    try:
        verify_native(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except (OSError, ValueError) as error:
        sys.exit(f"Native artifact check: {error}")
