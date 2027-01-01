# SPDX-License-Identifier: Apache-2.0
"""离线检查专用 TP2 的分配、线性页映射和最后一个有效位置。"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from vllm_ascend._310p.models.qwen4_exp.execution import TP2_LENGTH_BLOCKS, TP2_PAGE_SIZE

with patch.dict(sys.modules, torch=NS()):
    from vllm_ascend._310p.models.qwen4_exp.qsa_long import _linear_page_end


class Attention:
    block_size = 1152
    num_kv_heads = 1
    head_size = 256
    dtype = "fp16"

    def __init__(self, states):
        self.num_states = states


class State:
    page_size_bytes = 128
    shapes = dtypes = ()


def runner_methods():
    # 与 scripts/internal/check_cpu.py 一样只加载真实方法，避免导入 vLLM 和 NPU 运行时。
    path = Path(__file__).resolve().parents[1] / "vllm_ascend/_310p/worker/v2/model_runner.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [*source.body, *(f for cls in source.body if isinstance(cls, ast.ClassDef) for f in cls.body)]
    names = {"bind_tables", "linear_pages", "translate", "_allocate_kv_cache_tensors"}
    source.body = [f for f in nodes if isinstance(f, ast.FunctionDef) and f.name in names]
    scope = dict(
        OPTIMIZED=True, TP2_PAGE_SIZE=TP2_PAGE_SIZE, TP2_LENGTH_BLOCKS=TP2_LENGTH_BLOCKS,
        cdiv=lambda n, d: (n + d - 1) // d, AttentionSpec=Attention, MambaSpec=State,
        get_group_layer_layouts=lambda g: g.layouts, get_kv_cache_tensor_layers=lambda t: t,
        get_dtype_size=lambda dtype: 2, torch=NS(empty=lambda shape, **kwargs: shape, zeros=Mock(), int8="int8"),
        print=Mock(),
    )
    exec(compile(source, str(path), "exec"), scope)
    return NS(**scope)


def plan(slots, blocks, width, heads=1):
    # 只记录目标形状和字节数，不实际申请几 GiB 内存。
    methods = runner_methods()
    main = Attention(1152)
    main.num_kv_heads = heads
    layouts = [{"raw": Attention(4)}, {"kv": main, "groups": Attention(288)}]
    layouts.extend({f"gdn{i}": State()} for i in range(4))
    groups = [NS(layouts=g, layer_names=list(g)) for g in layouts]
    config = NS(num_blocks=blocks, kv_cache_groups=groups, kv_cache_tensors=[g.layer_names for g in groups])
    index = type("Indexer", (), {"get_name": lambda: "QWEN4_EXP_QSA_INDEXER"})
    kv = type("KV", (), {"uses_qsa_page_major_kv_view": True})
    backends = [NS(backend=index, layer_names=["raw", "groups"]),
                NS(backend=kv, layer_names=["kv"])]
    runner = NS(
        max_model_len=slots, max_num_reqs=1, device="cpu", kernel_block_sizes=[4, 1152],
        vllm_config=NS(parallel_config=NS(tensor_parallel_size=2), num_speculative_tokens=1),
        cache_config=NS(enable_prefix_caching=False), attn_groups=[backends],
        block_tables=NS(blocks_per_kv_block=[1] * 6, block_tables_cpu=[None, NS(shape=(1, width))]),
        _needs_kv_cache_zeroing_310p=lambda config: False,
    )
    caches = methods._allocate_kv_cache_tensors(runner, config, {})
    return caches, methods


class LengthTests(unittest.TestCase):
    def test_shapes_and_cost(self):
        for slots, blocks, pages in ((262145, 240, 228), (393217, 354, 342)):
            caches, methods = plan(slots, blocks, pages)
            self.assertEqual(caches["kv"], ((blocks, 1152, 1, 256),) * 2)
            self.assertEqual(caches["groups"], (blocks, 1, 288, 256))
            self.assertEqual(caches["raw"], (blocks, 1, 4, 256))
            self.assertEqual([c.args[0] for c in methods.torch.zeros.call_args_list], [3 * 128] * 4)
            expected = blocks * (2 * 1152 + 288 + 4) * 256 * 2 + 4 * 3 * 128
            self.assertEqual(methods.print.call_args.args[-1], expected)

    def test_reject_invalid_allocations(self):
        for args in ((262145, 354, 342), (393217, 240, 342), (393216, 354, 342),
                     (262145, 240, 227), (393217, 354, 341)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)
        # 14 个模拟 KV 头在 240 块时能放下，354 块时超出原有 5 GiB 保护。
        plan(262145, 240, 228, heads=14)
        with self.assertRaisesRegex(ValueError, "cache budget"):
            plan(393217, 354, 342, heads=14)

    def test_append_and_overwrite(self):
        for slots, pages in ((262145, 228), (393217, 342)):
            methods = runner_methods()
            save = Mock()
            state = Mock()
            counts = {(1, 0): pages - 1, (2, 0): 1}
            table = NS(num_blocks_np=counts, append_block_ids=save)
            methods.bind_tables(table, {2}, [state], slots)
            table.append_block_ids(0, ([7], [4], [8]), False)
            save.assert_called_once_with(0, ([7], [pages], [2]), False)
            state.zero_.assert_not_called()
            counts[1, 0] = pages
            for req, ids in ((0, ([7], [3], [])), (0, ([7], [0], [])), (1, ([7], [], []))):
                with self.assertRaises(ValueError):
                    table.append_block_ids(req, ids, False)
            save.assert_called_once()
            table.append_block_ids(0, ([7], [5, 3], [8, 9]), True)
            save.assert_called_with(0, ([7], [1, 2], [1, 2]), True)
            state.zero_.assert_called_once()

    def test_last_position_and_group(self):
        for slots, blocks in TP2_LENGTH_BLOCKS.items():
            for pos in (0, 1151, 1152, 262143, slots - 2):
                stop = _linear_page_end(pos, blocks)
                self.assertEqual(stop, pos // 1152 + 2)
                self.assertEqual(stop, (pos // 4) // 288 + 2)
                self.assertLessEqual(stop, blocks)
            with self.assertRaises(ValueError):
                _linear_page_end(slots - 1, blocks)
            with self.assertRaises(ValueError):
                _linear_page_end(-1, blocks)
        self.assertEqual(_linear_page_end(262144, 354), 229)
        self.assertEqual(_linear_page_end(393215, 354), 343)
