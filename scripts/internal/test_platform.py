# SPDX-License-Identifier: Apache-2.0
"""Offline tests. No Docker daemon, network, or Ascend hardware required."""
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.internal import artifacts, bench_hccl, build, layout, release

ROOT = Path(__file__).resolve().parents[2]


class HcclTests(unittest.TestCase):
    def test_tp_shapes(self):
        for tp in (2, 4, 8, 16):
            sizes = {name: (op, dtype, count) for name, op, dtype, count in bench_hccl.cases(tp)}
            self.assertEqual(sizes["draft_pair"], ("all_gather", "float32", 2))
            self.assertEqual(sizes["draft_logits"], ("all_gather", "float16", 248320 // tp))
            self.assertEqual(sizes["qsa_2048"], ("all_gather", "int32", 2048 * 512 // tp))
            for k in range(8):
                for concurrency in (1, 4):
                    n = (k + 1) * concurrency
                    self.assertEqual(sizes[f"hidden_{n}"], ("all_reduce", "float16", n * 2048))
            self.assertEqual(len(sizes), len(list(bench_hccl.cases(tp))))
        self.assertEqual(bench_hccl.summary([5, 1, 3]), {"p50": 3, "p95": 5, "p100": 5})

    @staticmethod
    def wall_rows(tp, p50):
        return [dict(case=name, op=op, tp=tp, dtype=dtype,
                     input_bytes=count * (2 if dtype == "float16" else 4),
                     timer="npu_event", warmup=5, samples=32, repeats=10,
                     wall_us=dict(p50=p50, p95=20, p100=25),
                     slowest_us=dict(p50=1, p95=2, p100=3))
                for name, op, dtype, count in bench_hccl.cases(tp)]

    def test_hccl_offline_summary(self):
        cmd = [ROOT / "scripts/bench_hccl.sh", "--summary"]
        with tempfile.TemporaryDirectory() as folder:
            # Both the executable and the log may be outside the working directory.
            for filename, tp, median in (("a.log", 2, 5), ("b.log", 8, 12)):
                records = self.wall_rows(tp, median)
                with (Path(folder) / filename).open("w") as log:
                    print("private startup message", file=log)
                    for record in reversed(records):
                        print(json.dumps(record), file=log)
                cmd.append(filename)
                out = subprocess.check_output(cmd, text=True, cwd=folder)
                self.assertNotIn("private", out)
                self.assertIn("TP2 p50", out)
                self.assertIn("draft_logits", out)
                self.assertEqual(out.count("hidden_"), 17)
            self.assertIn("TP8 p50", out)
            self.assertRegex(out, r"draft_pair +5.000 +20.000 +12.000 +20.000 +\+7.000")
            (Path(folder) / "b.log").write_text('{"case": "private truncated log')
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=folder)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("private", proc.stderr + proc.stdout)
            self.assertFalse(proc.stdout)

    def test_hccl_rejects_incompatible_logs(self):
        rows = self.wall_rows(4, 2)
        for bad in [[], rows[1:], rows + rows] + [
            [dict(rows[0], **change), *rows[1:]] for change in (
                dict(op="all_gather"), dict(tp=8), dict(input_bytes=1), dict(repeats=7),
                dict(wall_us=dict(p50=float("nan"), p95=2, p100=3)),
                dict(wall_us=dict(p50=3, p95=2, p100=3)),
                dict(wall_us=dict(p50=False, p95=2, p100=3)),
            )
        ]:
            with self.assertRaises(ValueError):
                bench_hccl.read_wall(map(json.dumps, bad))

    def test_device_check(self):
        info = """| 0 310P3 | OK | NA 35 |
| 0 2 | 0000:01:00.0 | 0 100 / 42000 |
| 0 310P3 | OK | NA 36 |
| 1 3 | 0000:01:00.0 | 0 200 / 42000 |
| No running processes found in NPU 0 |"""
        bench_hccl.check_idle(info, ["2", "3"])
        for bad in ("", info + "\n| 0 1 | 123 | python |", info.replace("OK", "Warning"),
                    info + "\n" + info.replace("0 100", "3 100"),
                    info.replace("0 200", "2 200"), info.replace("42000", "3000"),
                    info.replace("NA 35", "NA 80"), info.replace("NA 36", "NA NA")):
            with self.assertRaises(SystemExit):
                bench_hccl.check_idle(bad, ["2", "3"])
        with self.assertRaises(SystemExit):
            bench_hccl.check_idle(info, ["0", "1"])

    def test_bad_devices(self):
        for ids in ("", "0", "0,0", "0,-1", "0,1,", "0,01"):
            result = subprocess.run([ROOT / "scripts/bench_hccl.sh", ids], capture_output=True)
            self.assertEqual(result.returncode, 2)


class PlatformTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.log = self.work / "images"
        self.stub("uname", 'case "$1" in -s) echo Linux ;; *) echo "$MACHINE" ;; esac')
        self.stub("docker", """
case "$1 $2" in
  'info --format') printf 'runc\\nascend\\n' ;;
  'image inspect')
    echo "$3" >> "$LOG"
    if [ -n "${ONLY_IMAGE:-}" ] && [ "$3" != "$ONLY_IMAGE" ]; then exit 1; fi
    echo "$LOCAL_PLATFORM" ;;
  'run --rm')
    test "$DOCKER_DEFAULT_PLATFORM" = "$LOCAL_PLATFORM"
    printf "%s\\n" /custom/vllm /other/vllm_ascend /src-tree/csrc/build /other/vllm_ascend/_cann_ops_custom/vendors/alt/kernel/ascend310p
    echo ran >> "$LOG" ;;
  *) exit 2 ;;
esac
""")

    def stub(self, name, body):
        path = self.work / name
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def prepare(self, machine, profile, option, local="linux/amd64", status=0):
        self.log.write_text("")
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"],
                   LOG=str(self.log), MACHINE=machine, QWEN4_IMAGE=profile,
                   DOCKER_DEFAULT_PLATFORM="linux/386", LOCAL_PLATFORM=local)
        result = subprocess.run(["scripts/prepare.sh", option], cwd=ROOT, env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout.strip()

    def test_hccl_probe_is_bounded_and_native(self):
        self.stub("python3", 'test "$*" = "-B scripts/internal/bench_hccl.py --check 1,3,5,7 15"')
        self.stub("nproc", 'echo "$CORES"')
        self.stub("docker", """
case "$1 $2" in
  'image inspect') echo "$LOCAL_PLATFORM" ;;
  'run --rm')
    test "$DOCKER_DEFAULT_PLATFORM" = "$LOCAL_PLATFORM"
    case "$*" in
      *--runtime=ascend*) echo "$*" ;;
      *) printf "%s\\n" /custom/vllm /other/vllm_ascend /src-tree/csrc/build /other/vllm_ascend/_cann_ops_custom/vendors/alt/kernel/ascend310p ;;
    esac ;;
  *) exit 2 ;;
esac
""")
        for machine, arch in (("x86_64", "amd64"), ("aarch64", "arm64")):
            env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"], MACHINE=machine,
                       LOCAL_PLATFORM=f"linux/{arch}", QWEN4_IMAGE="release", CORES="16")
            args = subprocess.check_output(["scripts/bench_hccl.sh", "1,3,5,7"], cwd=ROOT, text=True, env=env)
            for option in ("--pull=never", "--network none", "--cpus=5", "ASCEND_VISIBLE_DEVICES=1,3,5,7",
                           "--memory=15g --memory-swap=15g", "--entrypoint timeout",
                           "--kill-after=15s 300s python3 -B /bench_hccl.py 4"):
                self.assertIn(option, args)
            env["CORES"] = "2"
            args = subprocess.check_output(["scripts/bench_hccl.sh", "1,3,5,7"], cwd=ROOT, text=True, env=env)
            self.assertIn("--cpus=2", args)

    def test_docker_cpu_limits(self):
        self.stub("nproc", """
test -z "${OMP_NUM_THREADS-}${OMP_THREAD_LIMIT-}"
test "$CORES" != missing || exit 127
echo "$CORES"
""")
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"], MACHINE="aarch64",
                   OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1", QWEN4_IMAGE="main")
        cmd = """source scripts/internal/pins.sh
for cap in 2 8 17; do docker_cpu_limit "$cap"; done
test "$OMP_NUM_THREADS:$OMP_THREAD_LIMIT" = 1:1
"""
        for cores in ("1", "2", "4", "8", "16", "32", "0", "2+3", "missing"):
            expected = int(cores) if cores.isdigit() and cores != "0" else 1
            got = subprocess.check_output(["bash", "-eu", "-c", cmd], cwd=ROOT, text=True, env=dict(env, CORES=cores))
            self.assertEqual(list(map(int, got.split())), [min(expected, cap) for cap in (2, 8, 17)])

    def test_offline_mode_only_relaxes_ascend_runtime(self):
        self.stub("docker", """
case "$1 $2" in
  'info --format') echo "$RUNTIME" ;;
  'image inspect') echo linux/amd64 ;;
  'run --rm') printf "%s\\n" /custom/vllm /other/vllm_ascend /src-tree/csrc/build /other/vllm_ascend/_cann_ops_custom/vendors/alt/kernel/ascend310p ;;
  *) exit 2 ;;
esac
""")
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"],
                   QWEN4_IMAGE="release", MACHINE="x86_64", RUNTIME="runc")
        for runtime, args, message in (
            ("runc", ["--image-only"], "Missing Docker runtime: ascend"),
            ("runc", [str(self.work)], "Missing Docker runtime: ascend"),
            ("ascend", ["--offline", str(self.work)], "Missing Docker runtime: runc"),
            ("runc", ["--offline", str(self.work)], "Model metadata: checksum failed"),
            ("runc", ["--offline", "--image-only"], "Usage:"),
        ):
            with self.subTest(runtime=runtime, args=args):
                result = subprocess.run(["scripts/prepare.sh", *args], cwd=ROOT, env=dict(env, RUNTIME=runtime),
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_prepare_source_selection(self):
        # The probe records the selected revision and stops before reading weights.
        shutil.copytree(ROOT / "scripts", self.work / "scripts")
        shutil.copyfile(ROOT / "versions.toml", self.work / "versions.toml")
        (self.work / "configs").mkdir()
        (self.work / "configs/model.sha256").write_text(
            hashlib.sha256((self.work / "versions.toml").read_bytes()).hexdigest() + "  versions.toml\n")
        (self.work / "scripts/internal/source.py").write_text(
            'import sys\nprint("source", *sys.argv[1:], file=sys.stderr)\nsys.exit(17)\n')
        (self.work / "scripts/internal/weights.py").write_text("import sys; sys.exit(18)")
        commit = next(line.split('"')[1] for line in (self.work / "versions.toml").read_text().splitlines()
                      if line.startswith("commit ="))
        for profile, flag, status in [("main", [], 18), ("release", [], 17), ("release", ["--offline"], 17)]:
            env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"],
                       LOG=str(self.log), MACHINE="aarch64", QWEN4_IMAGE=profile, LOCAL_PLATFORM="linux/arm64")
            result = subprocess.run(["scripts/prepare.sh", *flag, "."], cwd=self.work, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, status, result.stderr)
            if profile == "release":
                self.assertIn(" ".join(["source", commit, *flag]) + "\n", result.stderr)

    def test_native_images(self):
        pins = (ROOT / "versions.toml").read_text().splitlines()
        for machine, arch in (("aarch64", "arm64"), ("x86_64", "amd64")):
            for profile in ("release", "main"):
                key = arch if profile == "release" else arch + "_manifest"
                digest = next(line.split('"')[1] for line in pins if line.startswith(key + " ="))
                ref = self.prepare(machine, profile, "--image-ref")
                self.assertTrue(ref.endswith("@" + digest))
                self.assertEqual(self.log.read_text(), "")
                self.prepare(machine, profile, "--image-only", "linux/" + arch)
                self.assertEqual(self.log.read_text().splitlines(), [ref, "ran"])

    def test_release_snapshot_fallback_and_record(self):
        pins = (ROOT / "versions.toml").read_text().splitlines()
        newest, previous = [line.split('"')[1] for line in pins if line.startswith("arm64 =")][:2]
        with patch.dict(os.environ, ONLY_IMAGE=previous):
            self.prepare("aarch64", "release", "--image-only", "linux/arm64")
        attempts = self.log.read_text().splitlines()
        self.assertTrue(attempts[0].endswith("@" + newest))
        self.assertEqual(attempts[-2:], [previous, "ran"])
        record = self.work / "build-record"
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"],
                   MACHINE="aarch64", QWEN4_IMAGE="release")
        cmd = ["bash", "-ec", 'source scripts/internal/pins.sh; select_built_snapshot "$1"; '
               'echo "$child ${#snapshots[@]}"', "probe", str(record)]
        record.write_text(previous + "0" * 128)
        self.assertEqual(subprocess.check_output(cmd, cwd=ROOT, env=env, text=True).strip(), previous + " 1")
        record.write_text("sha256:" + "0" * 192)
        self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True).returncode, 0)

    def test_release_revision_is_tied_to_arch_and_digest(self):
        pins = {"docker": {"repository": "example.invalid/repo"}, "release": {"snapshots": [
            {"index": "new", "arm64": "new-arm", "ascend_commit": "second"},
            {"index": "old", "arm64": "old-arm", "amd64": "old-x86", "ascend_commit": "first"},
        ]}}
        for arch, ref, commit in (("arm64", "new-arm", "second"), ("arm64", "old", "first"),
                                  ("amd64", "old-x86", "first"), ("arm64", "new", "second")):
            self.assertEqual(layout.image_revision(pins, "release", arch, "example.invalid/repo@" + ref), commit)
        for arch, ref in (("arm64", "old-x86"), ("amd64", "new"), ("arm64", "unknown")):
            with self.assertRaisesRegex(ValueError, "ID mismatch"):
                layout.image_revision(pins, "release", arch, ref)

    def test_no_emulation_or_foreign_child(self):
        for profile in ("main", "release"):
            wrong = self.prepare("x86_64", profile, "--image-ref")
            self.prepare("aarch64", profile, "--image-only", status=1)
            attempts = self.log.read_text()
            self.assertNotIn(wrong.split("@")[1], attempts)
            self.assertNotIn("ran", attempts)
        self.prepare("armv7l", "main", "--image-only", status=1)
        self.assertFalse(self.log.read_text())

    def test_ep_mounts_need_both_expert_paths(self):
        package = self.work / "vllm_ascend"
        manifest = ROOT / "configs/overlay.sha256"
        for rel in ("_310p/fused_moe/grouped_topk_router.py", "_310p/fused_moe/token_dispatcher.py",
                    "_310p/quantization/methods/w8a8_dynamic.py"):
            path = package / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / "vllm_ascend" / rel, path)
        layout.check_ep_mounts(package, manifest)
        stale = self.work / "stale.sha256"
        stale.write_text("".join(line for line in manifest.read_text().splitlines(keepends=True)
                                 if not line.endswith("/token_dispatcher.py\n")))
        with self.assertRaisesRegex(ValueError, "Missing EP checksums"):
            layout.check_ep_mounts(package, stale)
        dispatcher = package / "_310p/fused_moe/token_dispatcher.py"
        dispatcher.write_text("# stale package\n")
        with self.assertRaisesRegex(ValueError, "Wrong EP mount"):
            layout.check_ep_mounts(package, manifest)
        dispatcher.unlink()
        with self.assertRaisesRegex(ValueError, "Wrong EP mount"):
            layout.check_ep_mounts(package, manifest)

    def test_cann_native_layout(self):
        with patch("platform.machine", return_value="aarch64"):
            (self.work / "x86_64-linux/devlib").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                build.cann_devlib(self.work)
            native = self.work / "aarch64-linux/devlib"
            native.mkdir(parents=True)
            self.assertEqual(build.cann_devlib(self.work), native)
            (self.work / "devlib").symlink_to(native)
            self.assertEqual(build.cann_devlib(self.work), self.work / "devlib")

    def test_arm_release_compares_native_files_with_image(self):
        staged, image = self.work / "staged", self.work / "image"
        staged.mkdir()
        image.mkdir()
        (staged / "__init__.py").write_text("pass")
        (staged / "model.py").write_text("pass")
        frontend = release.tree_sha(staged, release.files(staged))
        name = "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"
        library = self.work / "lib"
        library.write_bytes(b"native")
        (image / name).symlink_to(library)
        (staged / name).write_bytes(library.read_bytes())
        with patch("platform.machine", return_value="aarch64"), patch.object(release, "FRONTEND_SHA", frontend):
            release.verify_package(staged, image)
            (staged / name).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                release.verify_package(staged, image)
            (staged / name).unlink()
            (staged / name).symlink_to(library)
            with self.assertRaisesRegex(ValueError, "symlink"):
                release.verify_package(staged, image)

    def test_pythonpath_only_and_missing_packages(self):
        # The CLI sees image PYTHONPATH. Isolated mode would miss this layout.
        folder = self.work / "lib/python/site-packages/test_ascend"
        folder.mkdir(parents=True)
        (folder / "__init__.py").touch()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(folder.parent)]))
        probe = "from scripts.internal.layout import package_dir; print(package_dir('test_ascend'))"
        result = subprocess.check_output([sys.executable, "-B", "-c", probe], env=env, cwd=self.work, text=True)
        self.assertEqual(Path(result.strip()), folder)
        with patch("importlib.util.find_spec", return_value=None), self.assertRaisesRegex(ValueError, "not found"):
            layout.package_dir("vllm_ascend")
        with patch("importlib.util.find_spec", return_value=SimpleNamespace(origin=None)):
            with self.assertRaisesRegex(ValueError, "namespace package"):
                layout.package_dir("vllm_ascend")

    def test_alternate_checkout_and_kernel_layout(self):
        repo = self.work / "custom"
        package = repo / "src/vllm_ascend"
        (repo / ".git").mkdir(parents=True)
        vendors = package / "_cann_ops_custom/vendors"
        for name in ("other", "native"):
            kernels = vendors / name / "ops/kernel/ascend310p"
            (kernels / "chunk_fwd_o_vllm").mkdir(parents=True)
        (kernels / "recurrent_gated_delta_rule_v310").mkdir()
        self.assertEqual(layout.kernel_dir(package), kernels)
        with patch("subprocess.check_output", return_value="abc\n"), patch("sys.stderr"):
            self.assertEqual(layout.checkout("vllm-ascend", package, "abc"), repo)
            with self.assertRaisesRegex(ValueError, "expected"):
                layout.checkout("vllm-ascend", package, "def")
        (vendors / "other/ops/kernel/ascend310p/recurrent_gated_delta_rule_v310").mkdir()
        with self.assertRaisesRegex(ValueError, "found 2"):
            layout.kernel_dir(package)

    def test_release_mount_requires_matching_entry_and_native_abi(self):
        entry = self.work / "__init__.py"
        entry.write_bytes(b"pass")
        digest = hashlib.sha256(entry.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "differs from"):
            layout.check_release_package(self.work, "0" * 64)
        (self.work / "vllm_ascend_C.incompatible-python.so").touch()
        with self.assertRaisesRegex(ValueError, "Python ABI"):
            layout.check_release_package(self.work, digest)
        # Only inspect ELF headers. No library or NPU backend is loaded.
        lib = self.work / "vllm_ascend_C.so"
        with open(sys.executable, "rb") as interpreter:
            header = bytearray(interpreter.read(20))
        lib.write_bytes(header)
        importlib.invalidate_caches()
        layout.check_release_package(self.work, digest)
        header[18] ^= 1
        lib.write_bytes(header)
        with self.assertRaisesRegex(ValueError, "ELF architecture"):
            layout.check_release_package(self.work, digest)

    def test_release_plugin_loading(self):
        def entry(name, attr):
            group = "vllm.platform_plugins" if name == "ascend" else "vllm.general_plugins"
            return importlib.metadata.EntryPoint(name, "vllm_ascend:" + attr, group)

        entries = [entry("ascend", "register"), entry("ascend_kv_connector", "register_connector"),
                   entry("ascend_model", "register_model"), entry("ascend_model_loader", "register_model_loader"),
                   entry("ascend_service_profiling", "register_service_profiling")]
        package = SimpleNamespace(**{ep.attr: lambda: self.fail("Called plugin") for ep in entries})
        with patch("importlib.metadata.distribution", return_value=SimpleNamespace(entry_points=entries)), \
                patch.dict(sys.modules, {"vllm_ascend": package}):
            layout.check_release_plugins()
            del package.register
            with self.assertRaisesRegex(ValueError, "Cannot load ascend"):
                layout.check_release_plugins()
            package.register = None
            with self.assertRaisesRegex(ValueError, "not callable"):
                layout.check_release_plugins()
            entries.pop(0)
            with self.assertRaisesRegex(ValueError, "platform_plugins"):
                layout.check_release_plugins()

    def test_mount_shadowed(self):
        with patch.object(layout, "package_dir", return_value=self.work / "other"):
            with self.assertRaisesRegex(ValueError, "expected mount"):
                layout.check_mounts(self.work / "vllm", self.work / "vllm_ascend", "release")

    def test_release_entry_point_required(self):
        with self.assertRaisesRegex(ValueError, "ascend/__init__.py"):
            release.verify_package(self.work)
        (self.work / "__init__.py").touch()
        with self.assertRaisesRegex(ValueError, "ascend/__init__.py"):
            release.verify_package(self.work)

    def test_incomplete_extraction_keeps_last_release(self):
        # Even a successful compiler and tar pipeline must not publish a partial package.
        shutil.copytree(ROOT / "scripts", self.work / "scripts")
        for name in ("versions.toml", "configs", "vllm_ascend", "csrc", "patches"):
            (self.work / name).symlink_to(ROOT / name)
        prior = self.work / "build/qwen4.prior"
        prior.mkdir(parents=True)
        current = prior.parent / "qwen4-release"
        current.symlink_to(prior.name)
        source = self.work / "source/vllm_ascend"
        source.mkdir(parents=True)
        (source / "__init__.py").write_text("pass")
        (self.work / "partial/ascend").mkdir(parents=True)
        self.stub("docker", """
case "$*" in
  "image inspect "*) echo linux/amd64 ;;
  *"/layout.py discover "*) printf "%s\\n" /x/vllm /y/vllm_ascend /z/csrc/build /y/vllm_ascend/_cann_ops_custom/vendors/x/kernel/ascend310p ;;
  *"/src/scripts/internal/build.py"*) tar -C partial -cf - . ;;
  *) exit 2 ;;
esac
""")
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"],
                   MACHINE="x86_64", QWEN4_IMAGE="release", VLLM_ASCEND_SRC=str(source.parent),
                   CANN_OPS_TRANSFORMER="")
        result = subprocess.run(["scripts/build.sh"], cwd=self.work, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ascend/__init__.py", result.stderr)
        self.assertEqual(current.resolve(), prior)

    def test_native_inventory(self):
        template = self.work / "artifacts-release.sha256"
        (self.work / "kernels.sha256").write_text("inputs")
        output = self.work / "out"
        folder = output / "gdn"
        folder.mkdir(parents=True)
        obj = folder / "kernel.o"
        obj.write_bytes(bytes.fromhex("7f454c4602010100000000000000000002002910") + b"native")
        meta = folder / "kernel.json"
        meta.write_text(json.dumps(dict(binFileName="kernel", binFileSuffix=".o",
                                        filePath="ascend310p/bin/gdn/kernel.json", sha256=artifacts.digest(obj))))
        model = output / "model.py"
        model.write_text("pass")
        pinned = dict(json.loads(meta.read_text()), sha256="0" * 64)
        expected = hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest()
        template.write_text(f"{'0'*64}  gdn/kernel.o\n{expected}  gdn/kernel.json\n"
                            f"{artifacts.digest(model)}  model.py\n")
        artifacts.verify_native(output, template, "image", "arm64", create=True)
        artifacts.verify_native(output, template, "image", "arm64")
        with self.assertRaisesRegex(ValueError, "stale"):
            artifacts.verify_native(output, template, "other", "arm64")
        manifest = output / "arm64-artifacts-release.sha256"
        original = manifest.read_text()
        manifest.write_text(original.replace("kernel.o", "../../outside"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            artifacts.verify_native(output, template, "image", "arm64")
        manifest.write_text(original)
        model.write_text("changed")
        with self.assertRaisesRegex(ValueError, "model.py"):
            artifacts.verify_native(output, template, "image", "arm64", create=True)
        model.write_text("pass")
        original = meta.read_text()
        meta.write_text(json.dumps(dict(json.loads(original), blockDim=77)))
        with self.assertRaisesRegex(ValueError, "unexpected GDN"):
            artifacts.verify_native(output, template, "image", "arm64", create=True)
        meta.write_text(original)
        obj.write_bytes(obj.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, r"kernel\.json: GDN metadata .*kernel\.o"):
            artifacts.verify_native(output, template, "image", "arm64")
        obj.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "AiCore"):
            artifacts.verify_native(output, template, "image", "arm64")

    def test_optimized_inventory(self):
        template = self.work / "artifacts.sha256"
        sources = self.work / "kernels.sha256"
        sources.write_text("inputs")
        root = self.work / "out"
        (root / "hc").mkdir(parents=True)
        optimized = root / "hc/row80.o"
        unchanged = root / "hc/wy54.o"
        header = bytes.fromhex("7f454c4602010100000000000000000002002910")
        optimized.write_bytes(header + b"new")
        unchanged.write_bytes(header + b"original")
        template.write_text(f"{'0'*64}  hc/row80.o\n{artifacts.digest(unchanged)}  hc/wy54.o\n")

        def verify(create=False):
            artifacts.verify_native(root, template, "image", "amd64", create=create)

        verify(True)
        verify()
        with self.assertRaisesRegex(ValueError, "unknown"):
            artifacts.verify_native(root, template, "image", "other", create=True)
        sources.write_text("changed")
        with self.assertRaisesRegex(ValueError, "stale"):
            verify()
        sources.write_text("inputs")
        optimized.write_bytes(header + b"different")
        with self.assertRaisesRegex(ValueError, "mismatch.*row80"):
            verify()
        original = template.read_text()
        template.write_text(original.replace("0"*64, artifacts.digest(optimized)))
        with self.assertRaisesRegex(ValueError, "old HC kernel"):
            verify(True)
        template.write_text(original)
        unchanged.write_bytes(header + b"different")
        with self.assertRaisesRegex(ValueError, "wy54.o"):
            verify(True)

    def test_gdn_variant_and_missing_targets(self):
        vendor = self.work / "vendor"
        op = "chunk_fwd_o_vllm"
        (vendor / op).mkdir(parents=True)
        gen = self.work / "binary/ascend310p/gen"
        gen.mkdir(parents=True)
        manifest = ROOT / "configs/artifacts-release.sha256"
        obj, = [Path(line.split()[1]) for line in manifest.read_text().splitlines()
                if f"  {op}/" in line and line.endswith(".o")]
        (vendor / obj).touch()
        with self.assertRaisesRegex(ValueError, "mount target"):
            layout.gdn_inputs(self.work, vendor, manifest, op)
        (vendor / obj.with_suffix(".json")).touch()
        with self.assertRaisesRegex(ValueError, "found 0"):
            layout.gdn_inputs(self.work, vendor, manifest, op)
        selected = gen / f"build-{op}-1.sh"
        selected.write_text(obj.stem)
        other = gen / f"build-{op}-2.sh"
        other.write_text("other variant")
        self.assertEqual(layout.gdn_inputs(self.work, vendor, manifest, op), (obj.stem, selected))
        other.write_text(obj.stem)
        with self.assertRaisesRegex(ValueError, "found 2"):
            layout.gdn_inputs(self.work, vendor, manifest, op)


class PrefillSchedulerTests(unittest.TestCase):
    def setUp(self):
        class Base:
            def __init__(self, align=False, prefix=False):
                self.need_mamba_block_aligned_split = align
                self.max_num_scheduled_tokens = 1024
                self.cache_config = SimpleNamespace(enable_prefix_caching=prefix, block_size=1152)
                self.hash_block_size = self.block_size = self.cache_config.block_size
                self.mamba_has_prefill_checkpoint_blocks = False
                self.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
                self.decisions = []

            def schedule(self, *offers):
                return [self._mamba_block_aligned_split(*args) for args in offers]

            def _mamba_block_aligned_split(self, *args):
                if not self.cache_config.enable_prefix_caching:
                    raise AssertionError("Unexpected cache alignment")
                self.last_offer = args
                return self.decisions.pop(0)

        spec = importlib.util.spec_from_file_location(
            "gdn_scheduler", ROOT / "vllm_ascend/_310p/models/qwen4_exp/scheduler.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=Base)}):
            spec.loader.exec_module(module)
        self.scheduler = module.AlignedPrefillScheduler
        self.unpadded = module.UnpaddedPrefillScheduler
        self.tail_cls = module.TailAlignedPrefillScheduler
        self.tail = module.TailAlignedPrefillScheduler()
        self.tail.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)

    def test_prefill_splits(self):
        scheduler = self.scheduler()
        self.assertTrue(scheduler.need_mamba_block_aligned_split)
        split = scheduler._mamba_block_aligned_split
        request = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=6015)
        for budget, expected in [(1, 1), (63, 63), (64, 64), (93, 64), (99, 64),
                                 (1021, 960), (1022, 960), (1024, 1024)]:
            self.assertEqual(scheduler.schedule((request, budget)), [expected])
        self.assertEqual(split(request, 99, 64, 29), 35 + 64)
        self.assertEqual(split(request, 98, 64, 29), 35)
        request.num_computed_tokens = 93
        self.assertEqual(scheduler.schedule((request, 34)), [34])
        self.assertEqual(split(request, 93), 35)
        request.num_computed_tokens = 5120
        self.assertEqual(split(request, 895), 895)
        for start in (6014, 6015, 6020):
            request.num_computed_tokens = start
            for width in (1, 2, 3):
                self.assertEqual(split(request, width), width)

    def test_residual_budget_defers_intermediate_prefill_only(self):
        scheduler = self.scheduler()
        fresh = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=6015)
        tail = SimpleNamespace(num_computed_tokens=6000, num_prompt_tokens=6015)
        decode = SimpleNamespace(num_computed_tokens=6015, num_prompt_tokens=6015)
        self.assertEqual(scheduler.schedule((fresh, 767), (fresh, 63)), [704, 0])
        self.assertEqual(scheduler.schedule((decode, 3), (fresh, 1021), (fresh, 61)), [3, 960, 0])
        self.assertEqual(scheduler.schedule((fresh, 64), (tail, 15), (decode, 3)), [64, 15, 3])
        self.assertEqual(scheduler.schedule((fresh, 0), (fresh, 63)), [0, 63])
        scheduler.max_num_scheduled_tokens = 32
        self.assertEqual(scheduler.schedule((decode, 3), (fresh, 29)), [3, 29])

    def test_tail_avoids_small_moe_batches(self):
        request = SimpleNamespace(num_computed_tokens=4096, num_prompt_tokens=5137)
        self.assertEqual(self.scheduler().schedule((request, 1024)), [1024])
        self.assertEqual(self.tail.schedule((request, 1024)), [896])
        self.assertEqual(self.tail.schedule((request, 832, 64, 64)), [768])
        request.num_computed_tokens = 4800
        self.assertEqual(self.tail.schedule((request, 337)), [337])
        request.num_computed_tokens = 4992
        decode = SimpleNamespace(num_computed_tokens=512, num_prompt_tokens=512)
        self.assertEqual(self.tail.schedule((decode, 3), (request, 144)), [3, 0])
        self.assertEqual(self.tail.schedule((request, 145)), [145])
        self.assertEqual(self.tail.schedule((request, 64)), [64])
        for width in (1, 2, 3):
            self.assertEqual(self.tail.schedule((decode, width)), [width])

    def test_tail_defers_tiny_first_piece_only(self):
        active = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=4735)
        waiting = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=5137)
        self.assertEqual(self.tail.schedule((active, 960), (waiting, 64)), [960, 0])
        self.assertEqual(self.tail.schedule((active, 896), (waiting, 128)), [896, 0])
        self.assertEqual(self.tail.schedule((active, 832), (waiting, 192)), [832, 192])
        self.assertEqual(self.tail.schedule((waiting, 64)), [64])
        short = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=64)
        self.assertEqual(self.tail.schedule((active, 960), (short, 64)), [960, 64])
        waiting.num_computed_tokens = 1024
        self.assertEqual(self.tail.schedule((active, 960), (waiting, 64)), [960, 64])
        waiting.num_computed_tokens = 0
        self.tail.scheduler_config.long_prefill_token_threshold = 128
        self.assertEqual(self.tail.schedule((active, 128), (waiting, 64)), [128, 64])

    def test_tail_bounds_and_progress(self):
        for budget in (192, 193, 255, 256, 1024):
            self.tail.max_num_scheduled_tokens = budget
            for length in range(budget + 1, budget * 2 + 193):
                request = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=length)
                while request.num_computed_tokens < length:
                    offer = min(length - request.num_computed_tokens, budget)
                    count, = self.tail.schedule((request, offer))
                    self.assertTrue(0 < count <= offer)
                    request.num_computed_tokens += count
                    if request.num_computed_tokens < length:
                        self.assertEqual(request.num_computed_tokens % 64, 0)
                    else:
                        if count == 1:
                            self.assertEqual((length - 1) % (budget // 64 * 64), 0)
                        else:
                            self.assertGreaterEqual(count, 129)

    def test_tail_mixed_offers(self):
        for length, offers, expected in [
            (5137, [1024] * 6, [1024] * 4 + [896, 145]),
            (5137, [896, 960, 960, 960, 1024, 1024], [896, 960, 960, 960, 1024, 337]),
            (4735, [704, 960, 960, 960, 1024, 1024], [704, 960, 960, 960, 960, 191]),
            (2049, [1024] * 3, [1024, 1024, 1]),
            (2050, [1024] * 3, [1024, 896, 130]),
            (4097, [1024] * 5, [1024] * 4 + [1]),
            (65280, [1024] * 64, [1024] * 63 + [768]),
        ]:
            with self.subTest(length=length, first=offers[0]):
                request = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=length)
                actual = []
                for offer in offers:
                    count, = self.tail.schedule((request, min(offer, length - request.num_computed_tokens)))
                    request.num_computed_tokens += count
                    actual.append(count)
                self.assertEqual(actual, expected)
                self.assertEqual(request.num_computed_tokens, length)

    def test_one_token_admission_excludes_placeholders(self):
        for cls in (self.unpadded, self.scheduler, self.tail_cls):
            sched = cls(align=True, prefix=True)
            for k in range(1, 8):
                for original in (1153, 1149):
                    # Includes a resumed request with four previously sampled tokens.
                    req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=original, num_tokens=1153)
                    sched.decisions = [1, k + 1]
                    self.assertEqual(sched.schedule((req, k + 1, 1152)), [1])
                    self.assertEqual(sched.last_offer, (req, 1, 1152, 0))
                    req.num_computed_tokens = 1153
                    self.assertEqual(sched.schedule((req, k + 1)), [k + 1])
                    self.assertEqual(sched.last_offer, (req, k + 1, 0, 0))
                req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=1, num_tokens=1)
                self.assertEqual(cls().schedule((req, k + 1)), [1])

    def test_cache_checkpoints_take_precedence_over_tail_padding(self):
        scheduler = self.tail_cls(align=True, prefix=True)
        req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=2309)
        # Cached through 1152, materialize the next full state and keep
        # the five-token remainder for the next invocation.
        scheduler.max_num_scheduled_tokens = 2048
        scheduler.decisions = [1152, 0, 643]
        self.assertEqual(scheduler.schedule((req, 1157, 1152)), [1152])
        self.assertEqual(scheduler.last_offer, (req, 1157, 1152, 0))
        self.assertEqual(scheduler.schedule((req, 63), (req, 895, 1152)), [0, 640])
        self.assertFalse(scheduler.decisions)
        req.num_computed_tokens = 2309
        scheduler.decisions = [3]
        self.assertEqual(scheduler.schedule((req, 3)), [3])

    def test_avoid_small_prefix_page_tails(self):
        for cls in (self.unpadded, self.scheduler, self.tail_cls):
            scheduler = cls(align=True, prefix=True)
            req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=7936)
            scheduler.decisions = [1024, 192, 1024]
            self.assertEqual(scheduler.schedule((req, 1024)), [960])
            req.num_computed_tokens = 960
            self.assertEqual(scheduler.schedule((req, 1024)), [192])
            req.num_computed_tokens = 0
            self.assertEqual(scheduler.schedule((req, 1024, 3456)), [960])
            scheduler.block_size = 640
            scheduler.decisions = [512, 640]
            self.assertEqual(scheduler.schedule((req, 512)), [448])
            self.assertEqual(scheduler.schedule((req, 640)), [640])
            scheduler.block_size = 1152
            scheduler.max_num_scheduled_tokens = 256
            req.num_computed_tokens = 768
            scheduler.decisions = [256]
            self.assertEqual(scheduler.schedule((req, 256)), [192])

    def test_prefix_budget_and_one_token_tail(self):
        sched = self.unpadded(align=True, prefix=True)
        req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=2303)
        sched.decisions = [1024, 1024, 128, 1024, 3]
        self.assertEqual(sched.schedule((req, 1024, 1152)), [960])
        req.num_prompt_tokens = 2177
        self.assertEqual(sched.schedule((req, 1024, 1152)), [1024])
        req.num_prompt_tokens = 2304
        sched.scheduler_config.long_prefill_token_threshold = 128
        self.assertEqual(sched.schedule((req, 128)), [128])
        self.assertEqual(sched.schedule((req, 1024, 1152)), [1024])
        req.num_computed_tokens = 2305
        self.assertEqual(sched.schedule((req, 3)), [3])

    def test_tail_small_capacity_keeps_alignment(self):
        request = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=193)
        for budget, limit in ((191, 0), (1024, 128)):
            self.tail.max_num_scheduled_tokens = budget
            self.tail.scheduler_config.long_prefill_token_threshold = limit
            self.assertEqual(self.tail.schedule((request, 128)), [128])
        self.tail.max_num_scheduled_tokens = 32
        self.assertEqual(self.tail.schedule((request, 16), (request, 16)), [16, 16])

    def test_alignment_does_not_override_cache_policy(self):
        for flag in ("prefix", "align"):
            with self.assertRaisesRegex(ValueError, "prefix"):
                self.scheduler(**{flag: True})
