# SPDX-License-Identifier: Apache-2.0
"""标准库离线回归，检查 TP2 选组分派、归一化顺序和 PV 输入宽度。"""
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


# 不加载 NPU 运行时，也不改变其他测试实际导入的 torch。
with patch.dict(sys.modules, torch=SimpleNamespace()):
    from vllm_ascend._310p.models.qwen4_exp import prefill, qsa_long


class TileTests(unittest.TestCase):
    def dispatch(self, profile, history, count, first=0):
        with patch.dict(os.environ, QWEN4_PREFILL=profile), prefill.target_scope():
            mode = prefill.tile_mode(history + first, history + count, first, count)
            return mode, *qsa_long._tile_kernels(mode, history + first)

    def test_local_topk_and_double_buffered_pv(self):
        for profile in ("p96", "p101"):
            for history, count, first in ((0, 4096, 2048), (4096, 1024, 0), (16352, 2048, 0)):
                self.assertEqual(self.dispatch(profile, history, count, first), ("pv49", False, "pipe53"))
            for history, count in ((16384, 1024), (61440, 1024), (61440, 2048), (64512, 1024)):
                self.assertEqual(self.dispatch(profile, history, count), ("pv49", True, "pipe53"))

    def test_original_selection_and_fallbacks(self):
        for count in (3840, 4096):
            self.assertEqual(self.dispatch("p96", 61440, count), ("pipe53", True, "pipe53"))
        self.assertEqual(self.dispatch("p96", 65536, 4096), ("shared", False, "shared"))
        self.assertEqual(self.dispatch("p96-base", 61440, 2048), ("pv49", False, "pv49"))
        for profile, history in (("generic", 61440), ("p96", 61441), ("p96", 64544)):
            self.assertEqual(self.dispatch(profile, history, 1024), (None, False, None))

    def test_softmax_width_and_zero_padding(self):
        # 用一行数据代表全部行和头。无效尾部和对齐列放大值，任何漏掩码都会改变结果。
        for source, width, pv in ((2064, 2051, "pipe53"), (2051, 2051, "pipe53"),
                                  (2051, 2051, "pv49"), (2064, 2064, "pipe53")):
            for valid in range(2048, 2052):
                scores = Row([0.] * valid + [100.] * (source - valid))
                invalid = Row([False] * valid + [True] * (width - valid))
                with patch.object(qsa_long, "torch") as torch:
                    torch.nn.functional.pad.side_effect = lambda row, pad: Row(row.values + [0.] * pad[1])
                    result = qsa_long._tile_probs(scores, invalid, "half", pv)
                expected = 2064 if pv == "pipe53" else 2051
                self.assertEqual(result.values, [1 / valid] * valid + [0.] * (expected - valid))


class Row:
    """一行概率的标量参考，维度、掩码和归一化方向必须一致。"""

    def __init__(self, values):
        self.values = values
        self.shape = (32, 1, 8, len(values))

    def __getitem__(self, key):
        return Row(self.values[key[-1]])

    def contiguous(self):
        return self

    def view(self, *shape):
        assert self.shape == shape
        return self

    def float(self):
        return self

    def masked_fill_(self, invalid, fill):
        self.values = [fill if mask else x for x, mask in zip(self.values, invalid.values, strict=True)]

    def softmax(self, dim):
        assert dim == -1
        weights = list(map(math.exp, self.values))
        total = sum(weights)
        return Row([w / total for w in weights])

    def to(self, dtype):
        assert dtype == "half"
        return self

    def flatten(self, start, end):
        assert (start, end) == (0, 1)
        return self
