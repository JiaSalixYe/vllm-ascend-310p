# SPDX-License-Identifier: Apache-2.0
"""Offline tests. No Docker daemon, network, or Ascend hardware required."""
import hashlib
import json
import os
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

    def test_native_images(self):
        pins = (ROOT / "versions.toml").read_text().splitlines()
        for machine, arch in (("aarch64", "arm64"), ("x86_64", "amd64")):
            for profile in ("release", "main"):
                key = arch if profile == "release" else arch + "_manifest"
                digest, = [line.split('"')[1] for line in pins if line.startswith(key + " =")]
                ref = self.prepare(machine, profile, "--image-ref")
                self.assertTrue(ref.endswith("@" + digest))
                self.assertEqual(self.log.read_text(), "")
                self.prepare(machine, profile, "--image-only", "linux/" + arch)
                self.assertEqual(self.log.read_text().splitlines(), [ref, "ran"])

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
        (staged / "__init__.py").touch()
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

    def test_mount_shadowed(self):
        with patch.object(layout, "package_dir", return_value=self.work / "other"):
            with self.assertRaisesRegex(ValueError, "expected mount"):
                layout.check_mounts(self.work / "vllm", self.work / "vllm_ascend", "release")

    def test_release_entry_point_required(self):
        with self.assertRaisesRegex(ValueError, "ascend/__init__.py"):
            release.verify_package(self.work)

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
