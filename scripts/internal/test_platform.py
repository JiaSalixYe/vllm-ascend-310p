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

from scripts.internal import artifacts, build, layout, release

ROOT = Path(__file__).resolve().parents[2]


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
        artifacts.verify_arm(output, template, "image", create=True)
        artifacts.verify_arm(output, template, "image")
        with self.assertRaisesRegex(ValueError, "stale"):
            artifacts.verify_arm(output, template, "other")
        manifest = output / "arm64-artifacts-release.sha256"
        original = manifest.read_text()
        manifest.write_text(original.replace("kernel.o", "../../outside"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            artifacts.verify_arm(output, template, "image")
        manifest.write_text(original)
        model.write_text("changed")
        with self.assertRaisesRegex(ValueError, "model.py"):
            artifacts.verify_arm(output, template, "image", create=True)
        model.write_text("pass")
        original = meta.read_text()
        meta.write_text(json.dumps(dict(json.loads(original), blockDim=77)))
        with self.assertRaisesRegex(ValueError, "unexpected GDN"):
            artifacts.verify_arm(output, template, "image", create=True)
        meta.write_text(original)
        obj.write_bytes(obj.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, r"kernel\.json: GDN metadata .*kernel\.o"):
            artifacts.verify_arm(output, template, "image")
        obj.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "AiCore"):
            artifacts.verify_arm(output, template, "image")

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
