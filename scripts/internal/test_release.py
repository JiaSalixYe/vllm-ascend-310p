# SPDX-License-Identifier: Apache-2.0
"""Exercise release recovery in a disposable tree with real offline Docker and no NPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def check(work, model, source, *, failure=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
    env.update(QWEN4_IMAGE="release", VLLM_ASCEND_SRC=str(source), CANN_OPS_TRANSFORMER="")
    result = subprocess.run(["./scripts/serve.sh", str(model), "--check"], cwd=work, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, flush=True)
    if failure:
        if result.returncode == 0 or failure not in result.stdout:
            raise RuntimeError(f"Expected rejection for {failure}")
    elif result.returncode or "Local files checked. No devices started." not in result.stdout:
        raise RuntimeError("Release mount check failed")


def main(model):
    source = Path(os.environ.get("VLLM_ASCEND_SRC", ROOT / "build/vllm-ascend-7cb14fdba")).resolve(strict=True)
    original = ROOT / "build/qwen4-release"
    entry = Path("ascend/__init__.py")
    expected = (source / "vllm_ascend/__init__.py").read_bytes()
    if not expected or (original / entry).read_bytes() != expected:
        sys.exit("Start with a complete, prepared release and pinned source tree")
    with tempfile.TemporaryDirectory(dir=(ROOT / "build").resolve(), prefix="release-test.") as tmp:
        work = Path(tmp)
        for name in ("scripts", "configs", "vllm_ascend", "csrc", "patches"):
            shutil.copytree(ROOT / name, work / name)
        shutil.copyfile(ROOT / "versions.toml", work / "versions.toml")
        prior = work / "build/qwen4.prior"
        shutil.copytree(original, prior, symlinks=True)
        link = prior.parent / "qwen4-release"
        link.symlink_to(prior.name)
        check(work, model, source)
        if link.resolve() != prior:
            raise RuntimeError("Healthy build was unexpectedly replaced")
        if (prior / entry).resolve(strict=True) != prior / entry:
            raise RuntimeError("Refusing to alter a redirected entry")
        (prior / entry).unlink()
        check(work, model, work / "absent", failure="Set VLLM_ASCEND_SRC")
        if link.resolve() != prior:
            raise RuntimeError("Failed repair changed the published build")
        check(work, model, source)
        recovered = link.resolve(strict=True)
        if recovered == prior or (prior / entry).exists() or (recovered / entry).read_bytes() != expected:
            raise RuntimeError("Expected an isolated rebuild with the pinned entry")
        check(work, model, work / "absent")
        if link.resolve() != recovered:
            raise RuntimeError("Second check unexpectedly rebuilt the package")
        print("PASS: missing entry recovered, previous build preserved, repeated check stable")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/internal/test_release.py MODEL_DIR")
    main(Path(sys.argv[1]).resolve(strict=True))
