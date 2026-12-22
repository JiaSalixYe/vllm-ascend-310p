# SPDX-License-Identifier: Apache-2.0
"""Run after scripts/build.sh with a local checkpoint. Docker is stubbed."""
import os
import platform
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
    release = os.getenv("QWEN4_IMAGE", "main") == "release"
    output = "build/qwen4-release" if release else "build/qwen4-current"
    artifacts = "artifacts-release" if release else "artifacts"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("scripts", "configs", "vllm_ascend", "csrc", output):
            shutil.copytree(root / name, work / name)
        shutil.copy(root / "versions.toml", work)
        docker = work / "docker"
        docker.write_text('''#!/bin/sh
echo "$*" >> docker.log
case "$*" in
  *"/layout.py discover "*) printf "%s\\n" /alt/vllm /python/site-packages/vllm_ascend /src-tree/csrc/build /python/site-packages/vllm_ascend/_cann_ops_custom/vendors/native/kernel/ascend310p ;;
esac
if [ "$1 $2" = "image inspect" ]; then echo "$DOCKER_DEFAULT_PLATFORM"; fi
''')
        docker.chmod(0o755)
        nproc = work / "nproc"
        nproc.write_text('#!/bin/sh\necho "$TEST_CPUS"\n')
        nproc.chmod(0o755)
        log = work / "docker.log"

        def run(*args, status=0, error=None, prefill=None, tp=None, devices=None, memory=None,
                route=None, mode=None, cpus=16, **settings):
            log.write_text("")
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], TEST_CPUS=str(cpus))
            for key in ("QWEN4_QSA", "QWEN4_TP", "QWEN4_DEVICES", "QWEN4_PREFILL",
                        "QWEN4_HOST_MEMORY_GIB", "QWEN4_PATH", "QWEN4_MODE", "QWEN4_MTP_K", "QWEN4_MTP_ROUTER",
                        "QWEN4_MTP_QSA", "QWEN4_MTP_PREPARE", "QWEN4_MTP_DRAFT", "QWEN4_MTP_ARGMAX",
                        "QWEN4_GDN_ALIGN", "QWEN4_BATCH_MODE", "QWEN4_EP", "QWEN4_PREFIX_CACHING",
                        "QWEN4_QSA_METADATA", "QWEN4_PLE_INDICES", "QWEN4_PLE_LOOKUP"):
                env.pop(key, None)
            for key in ("MAX_MODEL_LEN", "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "NUM_GPU_BLOCKS"):
                env.pop("QWEN4_" + key, None)
            env.update({"QWEN4_" + key: value for key, value in settings.items()})
            if route is not None:
                env["QWEN4_PATH"] = route
            if mode is not None:
                env["QWEN4_MODE"] = mode
            if memory is not None:
                env["QWEN4_HOST_MEMORY_GIB"] = memory
            if tp is not None:
                env["QWEN4_TP"] = tp
            if devices is not None:
                env["QWEN4_DEVICES"] = devices
            if prefill is not None:
                env["QWEN4_PREFILL"] = prefill
            result = subprocess.run(
                ["./scripts/serve.sh", *args], cwd=work, capture_output=True, text=True,
                env=env,
            )
            assert result.returncode == status, (args, result.stderr)
            if error is not None:
                assert error in result.stderr, (error, result.stderr)
            if status:
                assert not log.read_text(), "unexpected Docker invocation"
            return log.read_text()

        for invalid in [(), ("--check",), (model, "--chek"), (model, ""), (model, "--check", "extra")]:
            run(*invalid, status=2)
        assert "--runtime=ascend" not in run(model, "--check")
        assert "--cpus=8 " in run(model)
        assert "--cpus=2 " in run(model, tp="8", cpus=2).splitlines()[-1]
        small = run(model, cpus=1)
        assert small.count("--cpus=1 ") == 1 + int(release)
        assert "--cpus=2 " not in small and "--cpus=8 " not in small
        for selected in ("tp2", "generic"):
            opts = run(model, route=selected)
            assert opts.count("QWEN4_PLE_INDICES=exact") == 1 and "QWEN4_PATH=" + selected in opts
            assert opts == run(model, route=selected, PLE_INDICES="exact")
            assert opts.count("QWEN4_PLE_LOOKUP=prefetch") == 1
            for lookup in ("prefetch", "mapped", "legacy"):
                actual = run(model, route=selected, PLE_LOOKUP=lookup)
                assert actual == opts.replace("QWEN4_PLE_LOOKUP=prefetch", "QWEN4_PLE_LOOKUP=" + lookup)
            legacy = run(model, route=selected, PLE_INDICES="checkpoint", error="rounded PLE indices")
            assert legacy == opts.replace("QWEN4_PLE_INDICES=exact", "QWEN4_PLE_INDICES=checkpoint")
        for invalid in ("", "1", "auto"):
            run(model, PLE_INDICES=invalid, status=2, error="QWEN4_PLE_INDICES")
            run(model, PLE_LOOKUP=invalid, status=2, error="QWEN4_PLE_LOOKUP")
        run(model, prefill="unknown", status=2)
        for bad in ("", "0", "1", "3", "6", "08", "12", "32", "-2", "2+2"):
            run(model, tp=bad, status=2)
        run(model, tp="8", memory="0", status=2)
        run(model, tp="8", devices="0,1,2,3", status=2)
        run(model, tp="4", prefill="p101", status=2)
        for bad in ("0,1", "0,1,1,2", "0,1,2,3,0", "0,1,2,", "0,1,2,03"):
            run(model, tp="4", devices=bad, status=2)
        run(model, tp="4", route="tp2", status=2)
        run(model, tp="2", route="generic", prefill="p96", status=2)
        run(model, mode="eager", status=2)
        run(model, route="generic", mode="invalid", status=2)
        run(model, route="generic", QSA="invalid", status=2)
        assert "QWEN4_QSA=local " in run(model, route="generic", QSA="local")
        assert "QWEN4_QSA=" not in run(model, route="tp2", QSA="local")
        for key in ("MAX_MODEL_LEN", "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "NUM_GPU_BLOCKS"):
            for value in ("", "0", "-1", "1+1", "08", "2 3", "999999999999999999999"):
                run(model, status=2, **{key: value})
            run(model, route="tp2", status=2, **{key: "2"})
        run(model, MAX_MODEL_LEN="1048577", status=2)
        run(model, MAX_NUM_SEQS="5", MAX_NUM_BATCHED_TOKENS="4", status=2)
        run(model, MAX_NUM_BATCHED_TOKENS="1", status=2)
        run(model, MAX_NUM_SEQS="2", prefill="p96", status=2)
        for option in ("MAX_MODEL_LEN", "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "NUM_GPU_BLOCKS"):
            assert "QWEN4_PATH=generic" in run(model, **{option: "4"})
        for tp in ("2", "4", "8", "16"):
            route = "generic" if tp == "2" else None
            assert "--runtime=ascend" not in run(model, "--check", tp=tp, route=route)
            multi = run(model, tp=tp, route=route)
            devices = ",".join(map(str, range(int(tp))))
            assert f"ASCEND_VISIBLE_DEVICES={devices} " in multi
            assert f"--tensor-parallel-size {tp} " in multi and f"QWEN4_TP={tp} " in multi
            assert "QWEN4_QSA=auto " in multi
            assert "--max-model-len 9216" in multi and "QWEN4_PATH=generic" in multi
            assert "--max-num-seqs 1 " in multi and "--max-num-batched-tokens 256 " in multi
            assert "--num-gpu-blocks-override 64 " in multi
            tuned = run(model, tp=tp, MAX_MODEL_LEN="262145", MAX_NUM_BATCHED_TOKENS="4096", MAX_NUM_SEQS="4")
            assert "--max-model-len 262145 " in tuned and "--max-num-seqs 4 " in tuned
            assert "--max-num-batched-tokens 4096 " in tuned and "--num-gpu-blocks-override" not in tuned
            assert "QWEN4_PATH=generic" in tuned and "--speculative-config" in tuned
            assert "--compilation-config" in tuned and "P29_BATCH=1" not in tuned
            assert "--num-gpu-blocks-override 128 " in run(model, tp=tp, NUM_GPU_BLOCKS="128")
            assert "--num-gpu-blocks-override" not in run(model, tp=tp, NUM_GPU_BLOCKS="auto")
            assert "P29_BATCH=1" not in multi and "QWEN4_PREFILL=generic" in multi
            assert "--memory=18g --memory-swap=18g" in multi
            for mode in ("graph-mtp", "graph", "eager-mtp", "eager"):
                cmd = multi if mode == "graph-mtp" else run(model, tp=tp, route=route, mode=mode)
                assert ("--speculative-config" in cmd) == mode.endswith("mtp")
                assert ("--enforce-eager" in cmd) == mode.startswith("eager")
                assert ("--compilation-config" in cmd) == mode.startswith("graph")
                if mode.startswith("graph"):
                    width = 2 if mode.endswith("mtp") else 1
                    assert f'"cudagraph_capture_sizes":[{width}]' in cmd
        assert "--enforce-eager" in run(model, tp="4", prefill="eager")
        custom = run(model, tp="4", devices="2,3,0,1", memory="40")
        assert "ASCEND_VISIBLE_DEVICES=2,3,0,1" in custom
        assert "--memory=40g --memory-swap=40g" in custom
        for mode in ("p96", "p96-base"):
            assert "QWEN4_PREFILL=" + mode in run(model, prefill=mode)
        obj = work / output / "hc/up100.o"
        if obj.exists():
            assert "QWEN4_PREFILL=p101" in run(model, prefill="p101")
            obj.write_bytes(b"bad")
        run(model, prefill="p101", status=2 if release else 1)
        commands = run(model).splitlines()
        precheck, = (line for line in commands if "/layout.py check " in line)
        launch, = (line for line in commands if "--runtime=ascend" in line)
        assert commands.index(precheck) < commands.index(launch)
        assert precheck.count("/kernel/ascend310p/") == 4
        assert "--max-model-len 262145 --max-num-batched-tokens 4096" in launch
        assert "--num-gpu-blocks-override 240" in launch and "--max-num-seqs 1 " in launch
        assert "QWEN4_PATH=tp2" in launch and "P29_BATCH=1" in launch
        assert "--tensor-parallel-size 2" in launch and "--speculative-config" in launch
        assert "QWEN4_PREFILL=p96" in launch and "--no-async-scheduling" in launch
        assert "--runtime=ascend" in launch and launch.count("/kernel/ascend310p/") == 4
        prefix = "arm64-" if platform.machine() in ("aarch64", "arm64") else ""
        assert f"/{prefix}{artifacts}.sha256:/qwen4-artifacts.sha256:ro" in launch
        assert ":/alt/vllm/models/qwen4_exp/amd/model.py:ro" in launch
        assert ":/python/site-packages/vllm_ascend/_310p/models:ro" in launch
        assert "-BP /layout.py check /alt/vllm /python/site-packages/vllm_ascend" in precheck
        if release:
            assert "/ascend,dst=/python/site-packages/vllm_ascend,readonly" in launch
            assert not (work / output / "__init__.py").exists()
            entry = work / output / "ascend/__init__.py"
            original = entry.read_bytes()
            entry.unlink()
            run(model, "--check", status=1, error="ascend/__init__.py")
            # Simulate a successful isolated rebuild and verify that --check
            # re-resolves the published symlink, without touching the damaged tree.
            prior = work / "build/qwen4.prior"
            (work / output).rename(prior)
            (work / output).symlink_to(prior.name)
            replacement = work / "build/qwen4.new"
            shutil.copytree(prior, replacement)
            (replacement / "ascend/__init__.py").write_bytes(original)
            (work / "scripts/build.sh").write_text(
                "#!/bin/sh\nset -e\necho attempt >> attempts\nln -sfnT qwen4.new build/qwen4-release\n"
            )
            recovered = run(model, "--check")
            assert "--runtime=ascend" not in recovered and "/qwen4.new/ascend,dst=/staged,readonly" in recovered
            assert not (prior / "ascend/__init__.py").exists()
            assert entry.read_bytes() == original
            run(model, "--check")
            assert (work / "attempts").read_text().splitlines() == ["attempt"]
            unexpected = work / output / "ascend/unexpected.py"
            unexpected.touch()
            run(model, "--check", status=1)
            unexpected.unlink()
        for folder, manifest in [(".", "overlay"), (".", "kernels"), (output, artifacts)]:
            for line in (work / "configs" / (manifest + ".sha256")).read_text().splitlines():
                path = work / folder / line.split()[1]
                original = path.read_bytes()
                path.unlink()
                run(model, "--check", status=1)
                path.write_bytes(original + b"corrupt")
                # Invalid JSON can fail before a digest is available.
                run(model, status=1, error=path.name)
                path.write_bytes(original)
        print("Serve argument, mount and integrity checks passed.")
