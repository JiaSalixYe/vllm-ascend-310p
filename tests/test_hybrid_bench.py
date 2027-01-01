# SPDX-License-Identifier: Apache-2.0
"""纯离线验证窗口填充和 A/B 统计口径。"""
import unittest
from unittest.mock import patch

from scripts.internal import bench_hybrid
from scripts.internal.compare_hybrid import compare


class BenchTests(unittest.TestCase):
    def test_decode_workloads(self):
        short, budget = bench_hybrid.workload("short")
        for name in ("medium", "long"):
            prompt, count = bench_hybrid.workload(name + "_decode")
            self.assertTrue(prompt.endswith(short))
            self.assertEqual(count, budget)
            self.assertEqual(prompt.split("\n\n")[0], bench_hybrid.workload(name)[0].split("\n\n")[0])

    def test_limit(self):
        prompt, count = bench_hybrid.workload("limit")
        # 首次余 100 个位置，追加三行后余七个。模拟分词器在边界合并一个 token。
        target = 393216 - count
        with patch.object(bench_hybrid, "token_count", side_effect=[target-100, target-7, target-1, target]):
            filled = bench_hybrid.fill_limit(prompt, target)
        self.assertEqual(len(filled.splitlines()), len(prompt.splitlines()) + 3)
        self.assertIn("731924", filled[:40])
        self.assertTrue(filled.endswith(prompt[-100:]))
        with patch.object(bench_hybrid, "token_count", return_value=target + 1):
            with self.assertRaises(ValueError):
                bench_hybrid.fill_limit(prompt, target)

    def test_compare(self):
        def sample(value):
            return dict(prompt=10, output=150, sha="a", ttft=1.5, elapsed=12, decode=value)
        a = {"test": [sample(1), sample(10), sample(30), sample(20)]}
        b = {"test": [sample(400), sample(15), sample(45), sample(30)]}
        result = compare(a, b)["test"]
        self.assertEqual(result["decode"]["delta_pct"], 50)
        self.assertEqual(result["repeats"], 3)
        b["test"][-1]["sha"] = "b"
        with self.assertRaises(ValueError):
            compare(a, b)
        b["test"].pop()
        with self.assertRaises(ValueError):
            compare(a, b)
