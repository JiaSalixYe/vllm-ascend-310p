# SPDX-License-Identifier: Apache-2.0
"""离线检查 PLE 哈希入口的三项实际输入及设备读取次数，无需加载 NPU 后端。"""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "vllm_ascend/_310p/models/qwen4_exp/model_state.py"


class Base:
    def prepare_inputs(self, batch, req):
        # 模拟父类在本轮调用 _prepare_ngram_context。未生成快照时必须回退。
        if req.history is not None:
            self._ple_history_cpu = NS(long=lambda: req.history)
        return batch.inputs


def load_state():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "AscendQwen4Exp310ModelState")
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_inputs"]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    tree.body = [cls]
    torch = NS(int64=int, from_numpy=lambda values: NS(long=lambda: tuple(values)))
    scope = {"Base": Base, "torch": torch, "OPTIMIZED": True, "__package__": "_test_hybrid"}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE), "exec"), scope)
    return scope[cls.name](), scope


class HybridHistoryTests(unittest.TestCase):
    def setUp(self):
        self.state, self.scope = load_state()
        self.state.vllm_config = NS(num_speculative_tokens=1)
        self.layers = (Mock(), Mock())
        for layer in self.layers:
            layer.ngram_embedding.use_310p_graph_rows = True
        self.state._graph_ple_layers = self.layers
        self.state._ple_hash_constants_cpu = {layer: (1, 2, 3) for layer in self.layers}
        self.req = NS(history=((7, 8),))
        self.batch = NS(
            pcp=None, is_dummy=False, num_reqs=1, num_reqs_after_padding=1,
            num_tokens=2, num_tokens_after_padding=2, num_draft_tokens_per_req=[1],
            query_start_loc_np=[0, 2], is_prefilling_np=self.prefill(False),
            input_ids=MagicMock(), input_ids_cpu=(0, 0),
            inputs={"query_start_loc": object(), "ngram_context": object()},
        )
        self.view = self.batch.input_ids.__getitem__.return_value
        self.view.to.return_value = (248319, 0)
        self.hasher = Mock(side_effect=lambda *args, **kw: args[:3])
        for replacement in (
            patch.dict(sys.modules, {"_test_hybrid.ple": NS(ple_ngram_ids=self.hasher)}),
            patch.dict(os.environ, VLLM_310P_HYBRID="1", QWEN4_PREFILL="p96"),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)

    @staticmethod
    def prefill(value):
        flags = MagicMock()
        flags.__getitem__.return_value = flags.any.return_value = value
        return flags

    def test_real_device_pair_and_fresh_history(self):
        # 覆盖词表边界、EOS、拒绝后重写草稿和新请求。哈希过程本身不变。
        for history, tokens in [((7, 8), (248319, 0)), ((8, 248319), (19, 248044)),
                                ((248044, 248044), (1, 248319))]:
            self.req.history = (history,)
            self.view.to.return_value = tokens
            self.view.to.reset_mock()
            result = self.state.prepare_inputs(self.batch, self.req)
            self.assertIs(result, self.batch.inputs)
            self.batch.input_ids.__getitem__.assert_called_with(slice(None, 2))
            self.view.to.assert_called_once_with(device="cpu", dtype=int)
            for layer in self.layers:
                layer.ngram_embedding.stage_310p_graph_rows.assert_called_with(
                    (tokens, (0, 2), (history,)), cacheable=True)
        self.req.history = None
        self.check_fallback()

    def check_fallback(self, cacheable=True):
        self.view.to.reset_mock()
        self.state.prepare_inputs(self.batch, self.req)
        self.view.to.assert_not_called()
        for layer in self.layers:
            layer.ngram_embedding.stage_310p_graph_rows.assert_called_with(
                (self.view, self.batch.inputs["query_start_loc"], self.batch.inputs["ngram_context"]),
                cacheable=cacheable)

    def test_fallbacks_and_cache_exclusions(self):
        for attrs in (
            dict(pcp=object()), dict(is_dummy=True), dict(is_prefilling_np=self.prefill(True)),
            dict(num_reqs=2), dict(num_reqs_after_padding=2), dict(num_tokens=1),
            dict(num_tokens_after_padding=3), dict(num_draft_tokens_per_req=None),
            dict(num_draft_tokens_per_req=[0]), dict(query_start_loc_np=[0, 1]),
        ):
            with self.subTest(attrs=attrs), patch.multiple(self.batch, **attrs):
                self.check_fallback(cacheable=not (self.batch.is_dummy or self.batch.is_prefilling_np.any()))
        for env in (dict(VLLM_310P_HYBRID="0"), dict(QWEN4_PREFILL="p101"), dict(QWEN4_PREFILL="p96-base")):
            with self.subTest(env=env), patch.dict(os.environ, **env):
                self.check_fallback()
        with patch.dict(self.scope, OPTIMIZED=False):
            self.check_fallback()
        with patch.object(self.state.vllm_config, "num_speculative_tokens", 2):
            self.check_fallback()

    def test_inactive_graph_never_reads_tokens(self):
        for layer in self.layers:
            layer.ngram_embedding.use_310p_graph_rows = False
        self.state.prepare_inputs(self.batch, self.req)
        self.view.to.assert_not_called()
        self.hasher.assert_not_called()
