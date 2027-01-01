# SPDX-License-Identifier: Apache-2.0
"""独立 CPU 测试。用真实 safetensors 分片和生产读取函数，无需导入 vLLM 或 NPU 后端。"""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _load_reader():
    path = Path(__file__).resolve().parents[1] / "vllm_ascend/models/qwen4_exp/ple_embedding.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    names = {"lookup_cpu", "init_310p_graph_rows", "stage_310p_graph_rows"}
    classes = [node for node in module.body if isinstance(node, ast.ClassDef)]
    module.body = [cls for cls in classes if cls.name == "_DecodeRows"]
    module.body += [fn for cls in classes for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    scope = dict(np=np, torch=torch, os=os, json=json, safe_open=safe_open)
    exec(compile(module, str(path), "exec"), scope)
    return scope


READER = _load_reader()
ENV = "VLLM_310P_PLE_CACHE_MIB"


class HybridPLETest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        first, last = (Path(folder.name) / name for name in ("a.safetensors", "b.safetensors"))
        # 原始位模式包含负零、非规格化数、无穷和 NaN。两个张量共用第一个文件。
        rows = torch.arange(8193 * 128, dtype=torch.int32).short().view(8193, 128).view(torch.bfloat16)
        save_file({"a": rows[:4096], "b": rows[4096:8192]}, str(first))
        save_file({"c": rows[8192:]}, str(last))
        self.table = SimpleNamespace(
            rows=len(rows), width=128, _cpu_shard_ends=np.array([4096, 8192, 8193]),
            shards=[(first, "a", 0, 4096), (first, "b", 4096, 8192), (last, "c", 8192, 8193)],
            _cpu_shard_files={}, _decode_rows=None,
        )
        self.addCleanup(self.table._cpu_shard_files.clear)
        self.table.lookup_cpu = READER["lookup_cpu"].__get__(self.table)
        advise = patch.object(os, "posix_fadvise", create=True)
        flag = patch.object(os, "POSIX_FADV_WILLNEED", 3, create=True)
        self.advise = advise.start()
        self.addCleanup(advise.stop)
        flag.start()
        self.addCleanup(flag.stop)
        self.reader = self.table._decode_rows = READER["_DecodeRows"](self.table, True, bulk=True)
        self.addCleanup(self.reader.close)

    def enable(self, value="1"):
        with patch.dict(os.environ, {ENV: value}):
            self.reader.init_cache(self.table)

    def check(self, ids, start=0, end=8193, dtype=torch.bfloat16, cacheable=True):
        with patch.object(self.table, "_decode_rows", None):
            expected = self.table.lookup_cpu(ids, start, end, dtype)
        result = self.table.lookup_cpu(ids, start, end, dtype, cacheable=cacheable)
        self.assertEqual(result.dtype, expected.dtype)
        self.assertTrue(torch.equal(result.view(torch.uint8), expected.view(torch.uint8)))
        return result

    def test_limit_and_close(self):
        with patch.dict(os.environ):
            os.environ.pop(ENV, None)
            self.reader.init_cache(self.table)
        self.enable("0")
        self.assertIsNone(self.reader.cache_bits)
        self.assertIsNone(self.reader.cache_tags)
        for value in ("-1", "1.5", "bad"):
            with self.assertRaisesRegex(ValueError, ENV):
                self.enable(value)
        self.enable()
        slots = len(self.reader.cache_tags)
        self.assertEqual(slots, (1 << 20) // (128 * 2 + 8))
        self.assertLessEqual(self.reader.cache_bits.nbytes + self.reader.cache_tags.nbytes, 1 << 20)
        self.reader.close()
        self.assertIsNone(self.reader.cache_bits)
        self.assertIsNone(self.reader.cache_tags)

    @unittest.skipUnless(Path("/ple_ssd.so").is_file(), "需要已构建的 Linux 直接读取库")
    def test_ssd_rows(self):
        import importlib.util

        # 单独加载 CPU 读取器，验证镜像实际的内核、文件系统与直接 I/O 支持。
        src = Path(__file__).resolve().parents[1] / "vllm_ascend/_310p/models/qwen4_exp/ple_ssd.py"
        spec = importlib.util.spec_from_file_location("ple_ssd", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.enable()
        self.reader.direct = direct = mod.DirectRows(self.table, self.reader.hints)
        ids = torch.arange(8193, dtype=torch.long).flip(0)
        ids = torch.cat((ids, ids[:200], torch.tensor([-1, 8193])))
        self.check(ids, cacheable=False)
        self.assertIs(self.reader.direct, direct)
        # 直接映射冲突、文件尾非对齐短块、跨分片及无所有权的行均已包含。
        with patch.object(direct, "_fetch", side_effect=AssertionError("重复热行仍读盘")):
            self.check(torch.arange(192), cacheable=False)
            self.check(torch.arange(12))
        self.check(ids, start=4095, end=8200, dtype=torch.float16)
        self.assertIs(self.reader.direct, direct)
        # 读错时整批走原路径，避免混入部分完成的数据。
        with patch.object(direct, "_fetch", side_effect=OSError("I/O 错误")):
            self.check(ids, cacheable=False, dtype=torch.float32)
        self.assertIsNone(self.reader.direct)

    def test_conflicts_shards_and_ownership(self):
        self.enable()
        n = len(self.reader.cache_tags)
        ids = torch.tensor([[0, n, 2 * n, 0, n, -1], [8192, 4096, 4095, 8193, 255, 256]]).t()
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for lo, hi in ((0, 8193), (0, 4097), (4097, 8200), (10, 11)):
                self.check(ids, lo, hi, dtype)
                self.check(ids.flip(0), lo, hi, dtype)
        self.check(torch.empty((0, 16), dtype=torch.long))

    def test_merge_misses_and_skip_hits(self):
        self.enable()
        ids = torch.tensor([[5, 3, 4, 4, 2600, 8192, 8192, -1, 8193]])
        fd, base = self.reader.hints[0]
        self.check(ids)
        self.assertEqual(self.advise.call_count, 3)
        self.advise.assert_any_call(fd, base + 3 * 256, 3 * 256, 3)
        self.advise.reset_mock()
        with patch.object(self.reader, "_view", side_effect=AssertionError("命中后仍读文件")):
            self.check(ids, dtype=torch.float16)
        self.advise.assert_not_called()
        self.advise.side_effect = OSError("不支持预取")
        self.check(torch.tensor([3, 10, 8192]))
        self.advise.assert_called_once()
        self.assertIsNone(self.reader.hints)
        self.check(torch.tensor([11, 11, 10]))

    def test_graph_and_prefill(self):
        model = torch.nn.Module()
        model.embedding_dim = self.table.width
        model._cpu_checkpoint = self.table
        model._cpu_lookup_dtype = torch.float16
        model.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=8193)
        with patch.dict(os.environ, {ENV: "1"}):
            READER["init_310p_graph_rows"](model, 2, 16, torch.device("cpu"))
        address = model.graph_rows_310p.data_ptr()
        ids = torch.arange(32).reshape(2, 16)
        stage = READER["stage_310p_graph_rows"]
        stage(model, ids, cacheable=True)
        before = self.reader.cache_tags.copy()
        stage(model, ids + len(before), cacheable=False)
        self.check(ids.repeat(5, 1) + len(before))
        np.testing.assert_array_equal(self.reader.cache_tags, before)
        self.advise.reset_mock()
        stage(model, ids, cacheable=True)
        self.advise.assert_not_called()
        self.assertEqual(address, model.graph_rows_310p.data_ptr())
        expected = self.check(ids, dtype=torch.float16)
        self.assertTrue(torch.equal(model.graph_rows_310p.view(torch.uint8), expected.view(torch.uint8)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
