# SPDX-License-Identifier: Apache-2.0
"""检查真实 QSA 验证函数与双图管理器，覆盖预算边界、部分完成组和异常恢复。"""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from vllm_ascend._310p.models.qwen4_exp.hybrid_graph import (
    graph_limit, graph_manager, read_buckets, short_tables, use_short_graph,
)
from vllm_ascend._310p.models.qwen4_exp.contiguous_kv import slots
from vllm_ascend._310p.models.qwen4_exp.verify import verify


class MockGraph:
    def __init__(self, state):
        self.model_runner = NS(model_state=state)
        self.graphs = {}

    def capture(self, model, model_state):
        assert not self.graphs
        self.graphs[2] = getattr(model_state, "_capture_qsa_limit", 0) or model_state._capture_short_qsa

    def run_fullgraph(self, desc):
        return self.graphs[desc]

    def release_graphs(self):
        self.graphs.clear()


class GraphTests(unittest.TestCase):
    def test_buckets(self):
        limits = read_buckets("16384,131072", 393217)
        self.assertEqual(read_buckets(None, 262145), ())
        for bad in ("16384,16384", "131072,16384", "4096", "16384,65536,131072"):
            with self.assertRaises(ValueError):
                read_buckets(bad, 393217)
        batch = NS(num_reqs=1, num_reqs_after_padding=1, num_tokens=2, num_tokens_after_padding=2,
                   pcp=None, is_prefilling_np=np.array([False]), num_draft_tokens_per_req=[1])
        for end, expected in ((2048, 2048), (2049, 16384), (16384, 16384), (16385, 131072),
                              (131072, 131072), (131073, 0), (393216, 0), (16383, 16384)):
            batch.num_computed_tokens_np, batch.seq_lens_np = [end - 2], [end]
            self.assertEqual(graph_limit(batch, 2048, limits), expected)
        for key, value in (("pcp", True), ("num_tokens", 1), ("is_dummy", True),
                           ("num_draft_tokens_per_req", [0]), ("seq_lens_np", [1])):
            with patch.object(batch, key, value, create=True):
                self.assertEqual(graph_limit(batch, 2048, limits), 0)

    def test_bucket_manager(self):
        state = NS(_graph_long_qsa=(1,), _capture_short_qsa=False, _replay_short_qsa=False,
                   _qsa_buckets=(16384, 131072))
        with patch.dict(os.environ, VLLM_310P_HYBRID="1", VLLM_310P_SHORT_GRAPH="1"):
            manager = graph_manager(MockGraph, True)(state)
        manager.capture(None, state)
        for limit in (131072, 0, 16384, 2048, 16384, 65536):
            state._replay_qsa_limit = limit
            state._replay_short_qsa = limit == 2048
            self.assertEqual(manager.run_fullgraph(2), {2048: True, 65536: False}.get(limit, limit))
            self.assertFalse(manager.graphs[2])
        manager.release_graphs()
        self.assertIsNone(manager._bucket_graphs)

        class Incomplete(MockGraph):
            def capture(self, model, model_state):
                super().capture(model, model_state)
                if getattr(model_state, "_capture_qsa_limit", 0) == 16384:
                    self.graphs.clear()
        with patch.dict(os.environ, VLLM_310P_HYBRID="1", VLLM_310P_SHORT_GRAPH="1"):
            manager = graph_manager(Incomplete, True)(state)
        with self.assertRaises(RuntimeError):
            manager.capture(None, state)
        self.assertEqual(manager.graphs, {2: False})
        self.assertIsNone(manager._short_graphs)
        self.assertEqual(state._capture_qsa_limit, 0)
        self.assertFalse(state._capture_short_qsa)

    def test_all_short_positions(self):
        tables = short_tables(2048, "cpu")
        lanes, groups = torch.arange(4), torch.arange(512)
        for i in range(2048):
            pos = torch.tensor([i])
            ref = slots(groups, (pos + 1) // 4, pos, lanes)
            self.assertTrue(all(torch.equal(t[i], row) for t, row in zip(tables, ref)))

    def test_gate(self):
        for start in (0, 500, 2045, 2046, 2047, 2048, 262143, 393214):
            batch = NS(num_reqs=1, num_reqs_after_padding=1, num_tokens=2, num_tokens_after_padding=2,
                       pcp=None, is_prefilling_np=np.array([False]), num_draft_tokens_per_req=[1],
                       num_computed_tokens_np=[start], seq_lens_np=[start + 2])
            self.assertEqual(use_short_graph(batch, 2048), start <= 2046)
            batch.seq_lens_np[0] -= 1
            self.assertFalse(use_short_graph(batch, 2048))

    def test_dispatch(self):
        state = NS(_graph_long_qsa=(1,), _capture_short_qsa=False, _replay_short_qsa=False)
        with patch.dict(os.environ, VLLM_310P_HYBRID="1", VLLM_310P_SHORT_GRAPH="1"):
            self.assertIs(graph_manager(MockGraph, False), MockGraph)
            manager = graph_manager(MockGraph, True)(state)
        manager.capture(None, state)
        self.assertFalse(state._capture_short_qsa)
        for short in (True, False, True, False):
            state._replay_short_qsa = short
            self.assertEqual(manager.run_fullgraph(2), short)
            self.assertFalse(manager.graphs[2])
        state._replay_short_qsa = True
        with self.assertRaises(KeyError):
            manager.run_fullgraph(7)
        self.assertFalse(manager.graphs[2])
        manager.release_graphs()
        self.assertIsNone(manager._short_graphs)

    def test_exact_dense_selection(self):
        gen = torch.Generator().manual_seed(310)
        def rand(*shape):
            return torch.randn(*shape, generator=gen)
        q, k, v = rand(2, 4, 8), rand(2, 1, 8), rand(2, 1, 8)
        indexer = NS(compress_ratio=4, raw_key_cache=NS(key_cache=rand(2, 8, 1, 8)),
                     project_qk=lambda *_: (q, k))
        tables = short_tables(2048, "cpu")
        for start in (0, 2, 3, 1149, 1151, 2045, 2046, 2047, 2050, 4094, 16382):
            pos = torch.arange(start, start + 2)
            meta = torch.stack((pos // 4, (pos + 1) // 4), dim=1)
            args = (pos, torch.tensor([1]), pos + 1152, None, torch.arange(98304) + 288,
                    meta, None, None, None)
            pages = 2 + (start + 1) // 1152
            kv = (rand(pages, 1152, 1, 8), rand(pages, 1152, 1, 8))
            scores = rand(98304 + 288, 1, 8)
            if start in (2050, 16382):
                scores.zero_()
            outputs = []
            cases = [(), (torch.arange(4096),)]
            if start <= 2046:
                cases.extend([(torch.arange(512),), tuple(t.index_select(0, pos) for t in tables)])
            for extra in cases:
                writes = []
                def one(*values):
                    writes.append(int(values[3].item()))
                    return scores
                out = torch.empty_like(q)
                cache = tuple(t.clone() for t in kv)
                verify(one, indexer, None, pos, q, k, v, cache, out, args + extra, 0.25, 2048)
                self.assertEqual(writes, [start, start + 1])
                outputs.append((out, *cache))
            for candidate in outputs[1:]:
                for long, optimized in zip(outputs[0], candidate):
                    self.assertTrue(torch.equal(long, optimized))
