# SPDX-License-Identifier: Apache-2.0
"""用固定版本 vLLM 的真实选词函数核对 TP2 草稿归约，仅模拟设备投影和通信。"""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from vllm_ascend._310p.models.qwen4_exp import draft


def _load_functions(path, names, scope, cls=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body if cls is None else next(
        node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls
    )
    tree.body = [node for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(tree, str(path), "exec"), scope)
    return scope


class DraftReductionTests(unittest.TestCase):
    def test_switch_requires_both_gates(self):
        path = Path(__file__).resolve().parents[1] / "vllm_ascend/_310p/worker/v2/spec_decode/mtp_speculator.py"
        name = "_tp2_draft_reduction"
        check = _load_functions(path, {name}, {"os": os})[name]
        config = NS(use_local_argmax_reduction=True, num_speculative_tokens=1, draft_sample_method="greedy",
                    draft_model_config=NS(architectures=["Qwen4ExpMTP"]))
        with patch.dict(os.environ, QWEN4_TP2_DRAFT_REDUCE="1"):
            self.assertTrue(check(config, 2, False))
            for tp, dcp in ((4, False), (2, True)):
                with self.assertRaises(ValueError):
                    check(config, tp, dcp)
            for key, value in (("num_speculative_tokens", 2), ("draft_sample_method", "probabilistic"),
                               ("draft_model_config", NS(architectures=["OtherMTP"])),
                               ("use_local_argmax_reduction", False)):
                with patch.object(config, key, value), self.assertRaises(ValueError):
                    check(config, 2, False)
        with patch.dict(os.environ, QWEN4_TP2_DRAFT_REDUCE="0"):
            with self.assertRaises(ValueError):
                check(config, 2, False)
            config.use_local_argmax_reduction = False
            self.assertFalse(check(config, 2, False))

    def test_matches_full_logits(self):
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            self.skipTest("需在装有固定版本 vLLM 的环境中核对真实 logits 处理函数")
        self.processor_path = Path(spec.origin).parent / "model_executor/layers/logits_processor.py"
        width = 124160
        x = torch.zeros(1, 2048, dtype=torch.float16)
        x[0, 0] = 1
        # 每片只有最后 32 个词入围。让第一个未入围词拥有更高的原权重分数，
        # 并让近似分最高的词在精确复排后失胜，以同时验证两阶段都未被绕过。
        approx = torch.zeros((1, width), dtype=torch.float16)
        approx[0, -32:] = torch.arange(1, 33, dtype=torch.float16)
        for ties in (False, True):
            pairs, shards, models = [], [], []
            for rank in range(2):
                values = torch.zeros(width, 1, dtype=torch.float16)
                values[0] = 100
                values[[-5, -3]] = 7 if rank or ties else 6
                model, target, original = self._bind(values, rank, pairs)
                models.append(model)
                with patch.object(draft, "project", return_value=approx):
                    shards.append(model.compute_logits(x))
                    model.get_top_tokens(x)
                self.assertIs(model.lm_head, target.lm_head)
                self.assertIs(model.lm_head.quant_method, original)
                self.assertFalse(hasattr(target, "get_top_tokens"))
            expected = torch.cat(shards, -1).argmax(-1)
            self.assertEqual(expected.item(), (1 if ties else 2) * width - 5)
            self.assertEqual(len(pairs), 2)
            self.assertEqual([p.tolist()[0][1] for p in pairs], [width - 5, 2 * width - 5])
            for model in models:
                with patch.object(draft, "project", return_value=approx):
                    torch.testing.assert_close(model.get_top_tokens(x), expected)

    def _bind(self, values, rank, pairs):
        def gather(pair, dim):
            self.assertEqual(dim, -1)
            self.assertEqual(pair.dtype, torch.float32)
            self.assertEqual(tuple(pair.shape), (1, 2))
            if len(pairs) < 2:
                pairs.append(pair)
            return torch.cat(pairs if len(pairs) == 2 else [pair, pair], dim=-1)

        names = {"_apply_head", "_mask_outside_vocab", "get_top_tokens", "_get_logits", "forward"}
        scope = _load_functions(self.processor_path, names, {"torch": torch, "tensor_model_parallel_all_gather": gather},
                                cls="LogitsProcessor")
        proc = type("Processor", (), {key: scope[key] for key in names})()
        type(proc).__call__ = scope["forward"]
        proc.org_vocab_size = 248320
        proc.head_dtype, proc.scale, proc.soft_cap, proc.logits_as_input = None, 1.0, None, False
        # 原路径逐片保留，随后按全局词号拼接，作为整表 argmax 的对照。
        proc._gather_logits = lambda scores: scores
        # 只展开视图，避免 CPU 单测常驻两张约 500 MB 的权重表。
        weight = Mock(device=values.device)
        host = weight.detach.return_value.cpu.return_value.contiguous.return_value
        host.to.return_value = values.expand(-1, 2048)
        offsets = NS(org_vocab_start_index=rank * values.shape[0], num_org_vocab_padding=0)
        method = object()
        head = NS(tp_size=2, shard_indices=offsets, weight=weight, quant_method=method)
        target = NS(lm_head=head)
        model = NS(lm_head=head, logits_processor=proc, compute_logits=Mock())
        with patch.object(draft, "pack", return_value=(None, None)):
            draft.install(model, target, local_argmax=True)
        return model, target, method

    def test_fallback_and_once_only_marker(self):
        weight = Mock(device=torch.device("cpu"))
        head = NS(tp_size=2, weight=weight, quant_method=object())
        processor = NS(org_vocab_size=248320, get_top_tokens=Mock(return_value=torch.tensor([77])))
        original = Mock(return_value=torch.tensor([[0., 3., 3.]]))
        with patch.object(draft, "pack", return_value=(None, None)):
            model = NS(lm_head=head, logits_processor=processor, compute_logits=original)
            draft.install(model, NS())
            self.assertFalse(hasattr(model, "get_top_tokens"))
            model = NS(lm_head=head, logits_processor=processor, compute_logits=original)
            draft.install(model, NS(), local_argmax=True)
        with patch("builtins.print") as report:
            for x in (torch.zeros(2, 2048, dtype=torch.float16), torch.zeros(1, 2048)):
                self.assertEqual(model.get_top_tokens(x).item(), 1)
            processor.get_top_tokens.assert_not_called()
            report.assert_not_called()
            x = torch.zeros(1, 2048, dtype=torch.float16)
            for _ in range(2):
                self.assertEqual(model.get_top_tokens(x).item(), 77)
            report.assert_called_once()
            self.assertIn("QWEN4_TP2_DRAFT_REDUCE", report.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
