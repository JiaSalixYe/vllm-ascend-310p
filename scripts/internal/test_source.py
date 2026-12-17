# SPDX-License-Identifier: Apache-2.0
"""Offline release bootstrap tests. No Docker, external requests or model required."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts.internal import release, source

COMMIT = "a" * 40
PREFIX = f"vllm-ascend-{COMMIT}/vllm_ascend/"


def archive(output, name=PREFIX + "__init__.py", content=b"def register(): pass", link=False):
    with tarfile.open(fileobj=output, mode="w:gz") as tar:
        entry = tarfile.TarInfo(name)
        if link:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "/outside"
            content = b""
        entry.size = len(content)
        tar.addfile(entry, io.BytesIO(content))


class ReleaseSourceTests(unittest.TestCase):
    def setUp(self):
        stderr = patch("sys.stderr", new_callable=io.StringIO)
        stderr.start()
        self.addCleanup(stderr.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "build/cache"
        self.original = Path(tmp.name) / "upstream"
        pkg = self.original / "vllm_ascend"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_bytes(b"def register(): pass")
        digest = patch.object(release, "SOURCE_SHA", release.tree_sha(pkg, release.files(pkg)))
        digest.start()
        self.addCleanup(digest.stop)

    def test_fresh_and_cached(self):
        with patch.object(source, "download", side_effect=lambda rev, out: archive(out)) as download:
            for offline in (False, False, True):
                self.assertEqual(source.prepare(COMMIT, self.cache, None, offline), self.cache)
            self.assertEqual(download.call_count, 1)
            self.assertEqual(download.call_args.args[0], COMMIT)
            self.assertEqual(list(self.cache.parent.iterdir()), [self.cache])

    @patch.object(source, "download")
    def test_never_replace_explicit_or_broken_sources(self, download):
        self.assertEqual(source.prepare(COMMIT, self.cache, self.original, False), self.original)
        with self.assertRaisesRegex(ValueError, "Offline"):
            source.prepare(COMMIT, self.cache, None, True)
        with self.assertRaisesRegex(ValueError, "Missing"):
            source.prepare(COMMIT, self.cache, self.cache, False)
        entry = self.cache / "vllm_ascend/__init__.py"
        entry.parent.mkdir(parents=True)
        entry.touch()
        with self.assertRaisesRegex(ValueError, "empty"):
            source.prepare(COMMIT, self.cache, None, False)
        entry.write_bytes(b"local edits")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            source.prepare(COMMIT, self.cache, None, False)
        self.assertEqual(entry.read_bytes(), b"local edits")
        download.assert_not_called()

    def test_bad_archive_never_published(self):
        for options in (dict(content=b"tampered"), dict(name=PREFIX + "../outside.py"), dict(link=True)):
            with self.subTest(options=options), patch.object(source, "download",
                    side_effect=lambda rev, out: archive(out, **options)):
                with self.assertRaises(ValueError):
                    source.prepare(COMMIT, self.cache, None, False)
                self.assertEqual(list(self.cache.parent.iterdir()), [])

    def test_tunnel_stops_before_dns(self):
        with patch.object(source, "ip", return_value=[{"table": "vpn"}]), patch("socket.getaddrinfo") as dns:
            with self.assertRaisesRegex(ValueError, "routing"):
                source.direct_route()
            dns.assert_not_called()

    def request(self, response, output):
        with patch.object(source, "direct_route", return_value=("nic", "local", "remote")), \
                patch("socket.socket") as socket, patch("ssl.create_default_context") as context:
            tls = context.return_value.wrap_socket.return_value
            tls.getsockname.return_value = ("local", 0)
            tls.getpeername.return_value = ("remote", 443)
            tls.makefile.return_value = io.BytesIO(response)
            try:
                source.download(COMMIT, output)
            finally:
                raw = socket.return_value.__enter__.return_value
                raw.bind.assert_called_once_with(("local", 0))
                raw.connect.assert_called_once_with(("remote", 443))
                self.assertEqual(tls.sendall.call_count, 1)
                self.assertIn(f"GET /vllm-project/vllm-ascend/tar.gz/{COMMIT} ".encode(), tls.sendall.call_args.args[0])

    def test_direct_request_no_redirect_or_retry(self):
        with self.assertRaisesRegex(ValueError, "HTTP 302"):
            self.request(b"HTTP/1.1 302 Found\r\nLocation: /other\r\n\r\n", io.BytesIO())

    def test_content_length(self):
        for length, error in [(16, "Incomplete source archive"), (source.MAX_ARCHIVE + 1, "exceeds")]:
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, error):
                self.request(f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\nshort".encode(), io.BytesIO())

    def test_archive_body_with_and_without_content_length(self):
        for headers in (b"Content-Length: 5", b"Connection: close"):
            output = io.BytesIO()
            self.request(b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n\r\nvalid", output)
            self.assertEqual(output.getvalue(), b"valid")
