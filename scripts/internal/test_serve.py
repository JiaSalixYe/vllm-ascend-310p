# SPDX-License-Identifier: Apache-2.0
"""Run after scripts/build.sh with a local checkpoint. Docker is stubbed."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable assertions")
    root = Path(__file__).resolve().parents[2]
    model = str(Path(sys.argv[1]).resolve(strict=True))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("scripts", "configs", "vllm_ascend", "build/qwen4-current"):
            shutil.copytree(root / name, work / name)
        shutil.copy(root / "versions.toml", work)
        docker = work / "docker"
        docker.write_text('#!/bin/sh\necho "$*" >> docker.log\n')
        docker.chmod(0o755)
        log = work / "docker.log"

        def run(*args, status=0, prefill=None):
            log.write_text("")
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"])
            env.pop("QWEN4_PREFILL", None)
            if prefill is not None:
                env["QWEN4_PREFILL"] = prefill
            result = subprocess.run(
                ["./scripts/serve.sh", *args], cwd=work, capture_output=True, text=True,
                env=env,
            )
            assert result.returncode == status, (args, result.stderr)
            if status:
                assert not log.read_text(), "unexpected Docker invocation"
            return log.read_text()

        for invalid in [(), ("--check",), (model, "--chek"), (model, ""), (model, "--check", "extra")]:
            run(*invalid, status=2)
        assert "--runtime=ascend" not in run(model, "--check")
        run(model, prefill="unknown", status=2)
        for mode in ("p96", "p96-base"):
            assert "QWEN4_PREFILL=" + mode in run(model, prefill=mode)
        obj = work / "build/qwen4-current/hc/up100.o"
        if obj.exists():
            assert "QWEN4_PREFILL=p101" in run(model, prefill="p101")
            obj.write_bytes(b"bad")
        run(model, prefill="p101", status=1)
        launch = run(model)
        assert "QWEN4_PREFILL=p96" in launch and "--no-async-scheduling" in launch
        assert "--runtime=ascend" in launch and launch.count("/kernel/ascend310p/") == 4
        for folder, manifest in [(".", "overlay"), ("build/qwen4-current", "artifacts")]:
            for line in (work / "configs" / (manifest + ".sha256")).read_text().splitlines():
                path = work / folder / line.split()[1]
                original = path.read_bytes()
                path.unlink()
                run(model, "--check", status=1)
                path.write_bytes(original + b"corrupt")
                run(model, status=1)
                path.write_bytes(original)
        print("Serve argument, mount and integrity checks passed.")
