# SPDX-License-Identifier: Apache-2.0
"""Offline tests. No Docker daemon, network, or Ascend hardware required."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.internal import build, release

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
  'run -i')
    test "$DOCKER_DEFAULT_PLATFORM" = "$LOCAL_PLATFORM"
    cat >/dev/null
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
