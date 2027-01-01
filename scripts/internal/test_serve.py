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
  *"--entrypoint gcc "*)
    for arg in "$@"; do
      case "$arg" in
        *":/out") printf 'mock' > "${arg%:/out}/ple_ssd.so"; exit 0 ;;
      esac
    done
    exit 1 ;;
esac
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
            for key in ("QWEN4_GENERIC_FAST", "QWEN4_HC", "QWEN4_QSA", "QWEN4_TP", "QWEN4_DEVICES", "QWEN4_PREFILL",
                        "QWEN4_HOST_MEMORY_GIB", "QWEN4_PATH", "QWEN4_MODE", "QWEN4_MTP_K", "QWEN4_MTP_ROUTER",
                        "QWEN4_MTP_QSA", "QWEN4_MTP_PREPARE", "QWEN4_MTP_DRAFT", "QWEN4_MTP_ARGMAX",
                        "QWEN4_GDN_ALIGN", "QWEN4_GDN_TAIL", "QWEN4_BATCH_MODE", "QWEN4_EP", "QWEN4_PREFIX_CACHING",
                        "QWEN4_QSA_METADATA", "QWEN4_PLE_INDICES", "QWEN4_PLE_LOOKUP"):
                env.pop(key, None)
            for key in ("MAX_MODEL_LEN", "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "NUM_GPU_BLOCKS",
                        "HYBRID", "HYBRID_CONTEXT", "PLE_CACHE_MIB", "SHORT_GRAPH",
                        "QSA_BUCKETS", "QSA_SHARED_SLOTS", "TP2_DRAFT_REDUCE"):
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
        hybrid = run(model, HYBRID="1")
        run(model, PLE_LOOKUP="direct", status=2, error="QWEN4_HYBRID")
        assert "--num-gpu-blocks-override 354 --max-model-len 393217 " in hybrid
        assert "VLLM_310P_PLE_CACHE_MIB=64 " in hybrid and "VLLM_310P_SHORT_GRAPH=1 " in hybrid
        assert all(key not in hybrid for key in ("QSA_BUCKETS", "QSA_SHARED_SLOTS", "TP2_DRAFT_REDUCE",
                                                 "use_local_argmax_reduction"))
        v2 = run(model, HYBRID="1", QSA_BUCKETS="16384,131072", QSA_SHARED_SLOTS="1", TP2_DRAFT_REDUCE="1")
        assert "QWEN4_QSA_BUCKETS=16384,131072 " in v2 and "QWEN4_QSA_SHARED_SLOTS=1 " in v2
        assert "QWEN4_TP2_DRAFT_REDUCE=1 " in v2 and '"use_local_argmax_reduction":true' in v2
        for limits in ("2048", "16384,", "65536,16384", "16384,16384", "16384,65536,131072"):
            run(model, HYBRID="1", QSA_BUCKETS=limits, status=2)
        run(model, HYBRID="1", SHORT_GRAPH="0", QSA_BUCKETS="65536", status=2)
        run(model, HYBRID="1", SHORT_GRAPH="0", QSA_SHARED_SLOTS="1", status=2)
        run(model, HYBRID="1", TP2_DRAFT_REDUCE="2", status=2)
        run(model, TP2_DRAFT_REDUCE="1", status=2)
        control = run(model, HYBRID="1", HYBRID_CONTEXT="262144", SHORT_GRAPH="0", PLE_CACHE_MIB="0")
        assert "--num-gpu-blocks-override 240 --max-model-len 262145 " in control
        assert "VLLM_310P_PLE_CACHE_MIB=0 " in control and "VLLM_310P_SHORT_GRAPH=0 " in control
        run(model, route="generic", HYBRID="1", status=2)
        run(model, HYBRID="1", HYBRID_CONTEXT="524288", status=2)
        run(model, HYBRID="1", PLE_CACHE_MIB="513", status=2)
        run(model, SHORT_GRAPH="1", status=2)
        run(model, HYBRID="1", prefill="p96-base", status=2, error="QWEN4_HYBRID")
        direct = run(model, HYBRID="1", PLE_LOOKUP="direct")
        assert "--entrypoint gcc " in direct and "/ple_ssd.so:/ple_ssd.so:ro" in direct
        assert "QWEN4_PLE_LOOKUP=direct " in direct
        assert "--entrypoint gcc " not in hybrid and "/ple_ssd.so" not in hybrid
        assert "--cpus=2 " in run(model, tp="8", cpus=2).splitlines()[-1]
        small = run(model, cpus=1)
        assert small.count("--cpus=1 ") == 1 + int(release)
        assert "--cpus=2 " not in small and "--cpus=8 " not in small
        for invalid in ("", "2", "-1", "true", "1+0"):
            run(model, EP=invalid, status=2, error="QWEN4_EP")
            run(model, PREFIX_CACHING=invalid, status=2, error="QWEN4_PREFIX_CACHING")
        run(model, route="tp2", PREFIX_CACHING="1", status=2, error="Prefix caching")
        cached = run(model, PREFIX_CACHING="1")
        assert "QWEN4_PATH=generic" in cached and cached.count("--enable-prefix-caching") == 1
        assert cached.count("UnpaddedPrefillScheduler") == 1
        assert "UnpaddedPrefillScheduler" in run(model, MAX_NUM_SEQS="4")
        assert "--scheduler-cls" not in run(model, MAX_NUM_SEQS="4", mode="eager")
        assert "--no-enable-prefix-caching" not in cached
        run(model, route="tp2", EP="1", status=2, error="Expert parallelism")
        run(model, tp="3", EP="1", status=2, error="distribute 256 experts")
        dispatcher = "/_310p/fused_moe/token_dispatcher.py"
        ordinary = run(model, EP="0")
        assert "--no-enable-prefix-caching" in ordinary and "--enable-prefix-caching" not in ordinary
        expert = run(model, EP="1")
        assert "QWEN4_PATH=tp2" in ordinary and dispatcher not in ordinary
        assert "QWEN4_PATH=generic" in expert and dispatcher in expert
        assert "--speculative-config" not in expert and "--compilation-config" in expert
        check = run(model, "--check", EP="1", mode="graph")
        assert "--runtime=ascend" not in check and dispatcher in check
        assert "/qwen4-ep.sha256:ro" in check and check.rstrip().splitlines()[-2].endswith(" --ep")
        assert "/qwen4-ep.sha256" not in ordinary
        assert dispatcher not in run(model, route="generic")
        assert "QWEN4_QSA_METADATA=" not in ordinary
        assert ordinary.count("QWEN4_PLE_INDICES=exact") == 1
        for selected in ("tp2", "generic"):
            opts = run(model, route=selected)
            assert opts.count("QWEN4_PLE_INDICES=exact") == 1 and "QWEN4_PATH=" + selected in opts
            assert opts == run(model, route=selected, PLE_INDICES="exact")
            assert opts.count("QWEN4_PLE_LOOKUP=prefetch") == 1
            for lookup in ("prefetch", "mapped", "legacy", "window"):
                actual = run(model, route=selected, PLE_LOOKUP=lookup)
                assert actual == opts.replace("QWEN4_PLE_LOOKUP=prefetch", "QWEN4_PLE_LOOKUP=" + lookup)
            legacy = run(model, route=selected, PLE_INDICES="checkpoint", error="rounded PLE indices")
            assert legacy == opts.replace("QWEN4_PLE_INDICES=exact", "QWEN4_PLE_INDICES=checkpoint")
        for invalid in ("", "1", "auto"):
            run(model, PLE_INDICES=invalid, status=2, error="QWEN4_PLE_INDICES")
            run(model, PLE_LOOKUP=invalid, status=2, error="QWEN4_PLE_LOOKUP")
        run(model, QSA_METADATA="device", status=2, error="generic")
        run(model, route="generic", QSA_METADATA="host", status=2, error="QWEN4_QSA_METADATA")
        assert "QWEN4_QSA_METADATA=device" in run(model, route="generic", QSA_METADATA="device")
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
        for value in ("", "0", "8", "9", "10", "-1", "02", "1+1"):
            run(model, MTP_K=value, status=2)
        for mode in ("graph", "eager"):
            run(model, route="generic", mode=mode, MTP_K="2", status=2)
        run(model, route="tp2", MTP_K="2", status=2)
        run(model, route="tp2", MTP_K="7", status=2)
        run(model, route="generic", MTP_K="7", MAX_NUM_BATCHED_TOKENS="7", status=2)
        for k in range(3, 8):
            multi = run(model, MTP_K=str(k), MTP_DRAFT="graph", MTP_ROUTER="rowwise", MTP_QSA="batch")
            assert "QWEN4_PATH=generic" in multi and "P29_BATCH=1" not in multi
            assert "QWEN4_MTP_PREPARE=npu" in multi and "QWEN4_MTP_DRAFT=graph" in multi
            assert "QWEN4_MTP_ROUTER=rowwise" in multi and f"QWEN4_MTP_K={k}" in multi
            assert f'"num_speculative_tokens":{k}' in multi and f'"cudagraph_capture_sizes":[{k + 1}]' in multi
        run(model, GDN_ALIGN="1", status=2)
        run(model, GDN_ALIGN="tail", status=2)
        run(model, route="generic", GDN_ALIGN="2", status=2)
        run(model, MTP_PREPARE="npu", status=2)
        run(model, MTP_DRAFT="graph", status=2)
        run(model, BATCH_MODE="", status=2)
        run(model, BATCH_MODE="invalid", status=2)
        run(model, route="tp2", BATCH_MODE="stable", status=2)
        assert "QWEN4_PATH=generic" in run(model, BATCH_MODE="stable")
        assert "QWEN4_PATH=tp2" in run(model, BATCH_MODE="native")
        run(model, route="generic", MTP_DRAFT="invalid", status=2)
        run(model, route="generic", MTP_DRAFT="graph", MAX_MODEL_LEN="2048", status=2)
        run(model, route="generic", MTP_DRAFT="graph", MTP_K="2", MTP_PREPARE="host", status=2)
        run(model, route="generic", prefill="eager", MTP_DRAFT="graph", status=2)
        run(model, route="generic", prefill="eager", MTP_QSA="batch", status=2)
        for mode in ("eager", "graph", "eager-mtp"):
            run(model, route="generic", mode=mode, MTP_DRAFT="graph", status=2)
        run(model, MTP_ARGMAX="local", status=2)
        run(model, route="tp2", MTP_ARGMAX="local", status=2)
        run(model, route="generic", MTP_ARGMAX="invalid", status=2)
        run(model, route="generic", prefill="eager", MTP_ARGMAX="local", status=2)
        for mode in ("graph", "eager"):
            run(model, route="generic", mode=mode, MTP_ARGMAX="local", status=2)
        assert "use_local_argmax_reduction" not in run(model)
        run(model, route="generic", MTP_K="1", MTP_PREPARE="npu", status=2)
        run(model, route="generic", MTP_K="2", MTP_PREPARE="bad", status=2)
        run(model, MTP_QSA="batch", status=2)
        for mode in ("eager", "graph", "eager-mtp"):
            run(model, route="generic", mode=mode, MTP_QSA="batch", status=2)
        run(model, route="tp2", MTP_QSA="batch", status=2)
        run(model, MTP_K="2", MTP_QSA="invalid", status=2)
        run(model, mode="eager-mtp", MTP_K="2", MTP_QSA="batch", status=2)
        run(model, MTP_ROUTER="rowwise", status=2)
        run(model, route="generic", MTP_K="1", MTP_ROUTER="rowwise", status=2)
        run(model, mode="eager-mtp", MTP_K="2", MTP_ROUTER="rowwise", status=2)
        run(model, MTP_K="2", MTP_ROUTER="bad", status=2)
        assert "QWEN4_MTP_ROUTER=padded" in run(model, MTP_K="2", MTP_ROUTER="padded")
        run(model, MAX_MODEL_LEN="2", MTP_K="2", status=2)
        run(model, MAX_NUM_BATCHED_TOKENS="2", MTP_K="2", status=2)
        assert "QWEN4_PATH=tp2" in run(model, MTP_K="1")
        run(model, GENERIC_FAST="yes", status=2, error="QWEN4_GENERIC_FAST")
        run(model, GENERIC_FAST="1", route="tp2", status=2, error="generic")
        run(model, GENERIC_FAST="1", HC="", status=2, error="QWEN4_HC")
        run(model, GENERIC_FAST="1", MAX_MODEL_LEN="bad", status=2, error="positive decimal")
        assert "QWEN4_PATH=tp2" in run(model, GENERIC_FAST="0")
        preset = run(model, GENERIC_FAST="1")
        for part in ("QWEN4_PATH=generic", "--max-num-batched-tokens 2048", "QWEN4_PLE_LOOKUP=window",
                     "QWEN4_QSA=pipe", "QWEN4_QSA_METADATA=device", "QWEN4_HC=fused", "P29_BATCH=1",
                     "TailAlignedPrefillScheduler", "QWEN4_MTP_DRAFT=graph", "QWEN4_MTP_QSA=batch",
                     "--no-enable-prefix-caching"):
            assert part in preset, part
        assert "QWEN4_BATCH_MODE=stable" not in preset and "--enable-expert-parallel" not in preset
        assert "QWEN4_GDN_TAIL=" not in preset
        assert "QWEN4_GDN_TAIL=" not in run(model, GENERIC_FAST="1", MAX_NUM_SEQS="4")
        assert "QWEN4_PATH=tp2" in run(model, GDN_TAIL="0")
        for value in ("1", "2", "", "on"):
            run(model, route="tp2", GDN_TAIL=value, status=2, error="QWEN4_GDN_TAIL")
        run(model, GENERIC_FAST="1", GDN_TAIL="1", status=2, error="QWEN4_GDN_TAIL")
        run(model, BATCH_MODE="stable", GDN_TAIL="1", HC="torch", status=2, error="QWEN4_GDN_TAIL")
        for degree in ("2", "4", "8", "16"):
            stable = run(model, tp=degree, GENERIC_FAST="1", GDN_TAIL="1", BATCH_MODE="stable")
            replay = run(model, tp=degree, GENERIC_FAST="1", GDN_TAIL="1", MAX_NUM_SEQS="4")
            assert "QWEN4_GDN_TAIL=1" in stable and "QWEN4_BATCH_MODE=stable" in stable
            assert "QWEN4_GDN_TAIL=1" in replay and "QWEN4_BATCH_MODE=replay" in replay
        tail = work / output / "hc/steady.o"
        tail.rename(tail.with_suffix(".saved"))
        try:
            run(model, status=1, error="prepare.sh")
        finally:
            tail.with_suffix(".saved").rename(tail)
        override = run(model, GENERIC_FAST="1", QSA="local", HC="torch", MTP_DRAFT="eager",
                       GDN_ALIGN="0", MAX_NUM_BATCHED_TOKENS="512", MAX_NUM_SEQS="2", MTP_QSA="serial",
                       PLE_LOOKUP="mapped", QSA_METADATA="native")
        assert "QWEN4_QSA=local" in override and "QWEN4_PLE_LOOKUP=mapped" in override
        assert "QWEN4_BATCH_MODE=replay" in override and "--max-num-batched-tokens 512" in override
        assert "QWEN4_BATCH_MODE=" not in run(model, GENERIC_FAST="1", MAX_NUM_SEQS="4", BATCH_MODE="native")
        assert "QWEN4_BATCH_MODE=stable" in run(model, GENERIC_FAST="1", MAX_NUM_SEQS="4", BATCH_MODE="stable")
        assert "QWEN4_BATCH_MODE=replay" in run(model, BATCH_MODE="replay")
        assert not any(v in override for v in ("QWEN4_HC=", "P29_BATCH=", "QWEN4_MTP_DRAFT=",
                                                 "QWEN4_MTP_QSA=", "QWEN4_QSA_METADATA=", "TailAligned"))
        for options in (dict(mode="graph"), dict(mode="eager"), dict(mode="eager-mtp"), dict(MTP_K="2"),
                        dict(EP="1"), dict(MAX_MODEL_LEN="2048")):
            assert "QWEN4_MTP_DRAFT=graph" not in run(model, GENERIC_FAST="1", **options)
        run(model, route="tp2", HC="fused", status=2, error="generic")
        run(model, route="generic", HC="invalid", status=2, error="QWEN4_HC")
        assert "P29_BATCH" not in run(model, route="generic", HC="torch")
        run(model, route="generic", QSA="invalid", status=2)
        assert "QWEN4_QSA=pipe " in run(model, route="generic", QSA="pipe")
        assert "QWEN4_QSA=" not in run(model, route="tp2", QSA="pipe")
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
            assert "QWEN4_BATCH_MODE=" not in multi
            assert "QWEN4_BATCH_MODE=stable" in run(model, tp=tp, route=route, BATCH_MODE="stable")
            assert "use_local_argmax_reduction" not in multi
            assert "QWEN4_MTP_DRAFT=" not in multi
            for k in ("1", "2"):
                draft = run(model, tp=tp, route=route, MTP_DRAFT="graph", MTP_K=k)
                assert "QWEN4_MTP_DRAFT=graph" in draft and "QWEN4_PATH=generic" in draft
                assert ("QWEN4_MTP_PREPARE=npu" in draft) == (k != "1")
            for k, mode in (("1", "graph-mtp"), ("2", "eager-mtp")):
                local = run(model, tp=tp, route=route, mode=mode, MTP_K=k, MTP_ARGMAX="local")
                assert f'"num_speculative_tokens":{k},"use_local_argmax_reduction":true' in local
            assert "QWEN4_MTP_ROUTER=" not in multi
            assert "--scheduler-cls" not in multi and "QWEN4_MTP_QSA=" not in multi
            k1 = run(model, tp=tp, route=route, MTP_QSA="batch")
            assert "QWEN4_PATH=generic" in k1 and "QWEN4_MTP_QSA=batch" in k1
            assert "QWEN4_MTP_ROUTER=" not in k1 and "P29_BATCH=1" not in k1
            assert '"num_speculative_tokens":1' in k1 and '"cudagraph_capture_sizes":[2]' in k1
            aligned = run(model, tp=tp, MTP_K="2", MTP_QSA="batch", GDN_ALIGN="1")
            assert "--scheduler-cls vllm_ascend._310p.models.qwen4_exp.scheduler.AlignedPrefillScheduler" in aligned
            assert "QWEN4_MTP_QSA=batch" in aligned
            assert "QWEN4_MTP_PREPARE=npu" in aligned
            for draft_mode in ("graph-mtp", "eager-mtp"):
                device = run(model, tp=tp, route=route, mode=draft_mode, MTP_K="2")
                assert "QWEN4_MTP_PREPARE=npu" in device and "QWEN4_PATH=generic" in device
                host = run(model, tp=tp, route=route, mode=draft_mode, MTP_K="2", MTP_PREPARE="host")
                assert "QWEN4_MTP_PREPARE=" not in host
            for k in ("1", "2"):
                tail = run(model, tp=tp, route=route, MTP_K=k, MTP_QSA="batch", GDN_ALIGN="tail")
                assert "--scheduler-cls vllm_ascend._310p.models.qwen4_exp.scheduler.TailAlignedPrefillScheduler" in tail
                assert "QWEN4_PATH=generic" in tail and "QWEN4_MTP_QSA=batch" in tail
            assert "QWEN4_MTP_ROUTER=rowwise" in run(model, tp=tp, MTP_K="2", MTP_ROUTER="rowwise")
            eager = run(model, tp=tp, mode="eager-mtp", MTP_K="3")
            assert "--enforce-eager" in eager and '"num_speculative_tokens":3' in eager
            assert "QWEN4_MTP_PREPARE=npu" in eager and "QWEN4_MTP_ROUTER=" not in eager
            for mode in ("graph-mtp", "eager-mtp"):
                k2 = run(model, tp=tp, mode=mode, MTP_K="2")
                assert "QWEN4_PATH=generic" in k2 and "P29_BATCH=1" not in k2
                assert "--num-gpu-blocks-override" not in k2
                assert '"num_speculative_tokens":2' in k2
                assert ('"cudagraph_capture_sizes":[3]' in k2) == (mode == "graph-mtp")
                assert ("--enforce-eager" in k2) == (mode == "eager-mtp")
            devices = ",".join(map(str, range(int(tp))))
            assert f"ASCEND_VISIBLE_DEVICES={devices} " in multi
            assert f"--tensor-parallel-size {tp} " in multi and f"QWEN4_TP={tp} " in multi
            assert "QWEN4_QSA=auto " in multi and "QWEN4_HC=" not in multi
            fast = run(model, tp=tp, route="generic", HC="fused", QSA="pipe")
            assert "QWEN4_HC=fused " in fast and "QWEN4_QSA=pipe " in fast and "P29_BATCH=1 " in fast
            assert "--max-model-len 9216" in multi and "QWEN4_PATH=generic" in multi
            assert "--max-num-seqs 1 " in multi and "--max-num-batched-tokens 256 " in multi
            assert "--num-gpu-blocks-override 64 " in multi
            for options in (dict(MTP_K="7"), dict(PREFIX_CACHING="1"), dict(MTP_K="7", PREFIX_CACHING="1")):
                assert "--num-gpu-blocks-override" not in run(model, tp=tp, **options)
                explicit = run(model, tp=tp, NUM_GPU_BLOCKS="96", **options)
                assert "--num-gpu-blocks-override 96 " in explicit
            tuned = run(model, tp=tp, MAX_MODEL_LEN="262145", MAX_NUM_BATCHED_TOKENS="4096", MAX_NUM_SEQS="4")
            assert "--max-model-len 262145 " in tuned and "--max-num-seqs 4 " in tuned
            assert "--max-num-batched-tokens 4096 " in tuned and "--num-gpu-blocks-override" not in tuned
            assert "QWEN4_PATH=generic" in tuned and "--speculative-config" in tuned
            assert "--compilation-config" in tuned and "P29_BATCH=1" not in tuned
            assert "--num-gpu-blocks-override 128 " in run(model, tp=tp, NUM_GPU_BLOCKS="128")
            assert "--num-gpu-blocks-override" not in run(model, tp=tp, NUM_GPU_BLOCKS="auto")
            assert "P29_BATCH=1" not in multi and "QWEN4_PREFILL=generic" in multi
            assert "--enable-expert-parallel" not in multi
            for mode in ("eager", "graph"):
                ep = run(model, tp=tp, route=route, mode=mode, EP="1", BATCH_MODE="stable")
                assert ep.count("--enable-expert-parallel") == 1 and "QWEN4_PATH=generic" in ep
                assert "--speculative-config" not in ep
                assert "--no-enable-prefix-caching" in ep and dispatcher in ep
            for mode in ("graph-mtp", "eager-mtp"):
                run(model, tp=tp, route=route, mode=mode, EP="1", status=2, error="EP + MTP is disabled")
                run(model, "--check", tp=tp, route=route, mode=mode, EP="1", PREFIX_CACHING="1",
                    MTP_K="2", status=2, error="EP + MTP is disabled")
            combined = run(model, tp=tp, route=route, mode="graph-mtp", PREFIX_CACHING="1",
                           MTP_K="2", MTP_DRAFT="graph", GDN_ALIGN="tail")
            assert combined.count("--enable-prefix-caching") == 1 and "--no-enable-prefix-caching" not in combined
            assert "--enable-expert-parallel" not in combined and dispatcher not in combined
            assert "TailAlignedPrefillScheduler" in combined and "QWEN4_MTP_PREPARE=npu" in combined
            assert "--memory=18g --memory-swap=18g" in multi
            for mode in ("graph-mtp", "graph", "eager-mtp", "eager"):
                cmd = multi if mode == "graph-mtp" else run(model, tp=tp, route=route, mode=mode)
                assert ("--speculative-config" in cmd) == mode.endswith("mtp")
                assert ("--enforce-eager" in cmd) == mode.startswith("eager")
                assert ("--compilation-config" in cmd) == mode.startswith("graph")
                assert ('"mode":0' in cmd) == (mode == "graph")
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
        assert '"num_speculative_tokens":1' in launch and '"cudagraph_capture_sizes":[2]' in launch
        assert "QWEN4_MTP_ROUTER=" not in launch
        assert "QWEN4_MTP_PREPARE=" not in launch
        assert "QWEN4_MTP_DRAFT=" not in launch
        assert "QWEN4_BATCH_MODE=" not in launch
        assert "--enable-expert-parallel" not in launch
        assert "--scheduler-cls" not in launch and "QWEN4_MTP_QSA=" not in launch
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
