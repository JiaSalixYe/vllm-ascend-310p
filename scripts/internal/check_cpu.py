# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual 310P eager code with synthetic projected keys on CPU."""
from __future__ import annotations

import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import sys
import platform
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from qwen4_exp import draft, prefill, qsa_long as impl
from unittest.mock import patch

torch.set_num_threads(1)


# CPU reference tests only. Some ARM64 backends miscompute small transposed
# matmuls under emulation. Check the same row alone and in a batch against FP64.
def check_arm_matmul():
    generator = torch.Generator().manual_seed(310)
    q = torch.randn(2, 8, generator=generator)
    k = torch.randn(80, 8, generator=generator)
    reference = (q.double()[:, None] * k.double()).sum(-1)
    for n in (1, 2):
        torch.testing.assert_close((q[-n:] @ k.T).double(), reference[-n:], atol=1e-6, rtol=1e-5)


if platform.machine() in ("aarch64", "arm64"):
    try:
        check_arm_matmul()
    except AssertionError:
        print("ARM CPU matmul disagrees with FP64. Retrying CPU tests without MKLDNN.", flush=True)
        torch.backends.mkldnn.enabled = False
        check_arm_matmul()


def helpers(path, *names):
    # Load only the production functions, without importing the NPU backend.
    import ast
    source = Path(__file__).resolve().parents[2] / "vllm_ascend/_310p" / path
    module = ast.parse(source.read_text())
    functions = [*module.body, *(f for c in module.body if isinstance(c, ast.ClassDef) for f in c.body)]
    module.body = [f for f in functions if isinstance(f, (ast.FunctionDef, ast.ClassDef)) and f.name in names]
    scope = {"torch": torch}
    exec(compile(module, str(source), "exec"), scope)
    return scope


class PrefixCacheTest(unittest.TestCase):
    def test_only_unmapped_qsa_rings_use_compact_tables(self):
        env = helpers("worker/v2/model_runner.py", "_block_table_width_310p")
        env["is_circular_kv_cache_spec"] = lambda spec: spec == "ring"
        width = env["_block_table_width_310p"]
        for enabled in (False, True):
            env["DEVICE_QSA_METADATA"] = enabled
            self.assertEqual(width("ring", False, 8192, 1), 1 if enabled else 8192)
            self.assertEqual(width("ring", False, 4096, 0), 4096)
            self.assertEqual(width("ring", True, 8192, 1), 8192)
            self.assertEqual(width("mamba", False, 171, 173), 173)
            self.assertEqual(width("main", True, 171, 170), 171)

    def test_compressed_indexer_uses_310p_page_stride(self):
        env = helpers("worker/v2/model_runner.py", "_align_qsa_indexer_page")
        align = env["_align_qsa_indexer_page"]
        group = NS(backend=NS(get_name=lambda: "QWEN4_EXP_QSA_INDEXER"))
        for page in (1152, 640, 384, 256):
            group.kv_cache_spec = NS(block_size=page, num_states=page // 4)
            for tuned, ring in ((True, False), (False, True), (False, False)):
                env["OPTIMIZED"] = tuned
                builder = NS(storage_block_size=32, is_circular_buffer=ring, compress_ratio=4)
                align(group, builder)
                self.assertEqual(builder.storage_block_size, 32 if tuned or ring else page // 4)
            group.kv_cache_spec.num_states -= 1
            with self.assertRaises(ValueError):
                align(group, builder)
        align(NS(backend=NS(get_name=lambda: "GDN")), NS())

    def test_qsa_shared_prefix_private_suffix(self):
        from qwen4_exp import qsa_fallback, qsa_generic

        torch.manual_seed(412)
        page, length, dim, budget = 24, 53, 8, 8
        group_page = page // 4
        branches = []
        for branch in range(2):
            tensors = [torch.rand(length, heads, dim) for heads in (2, 1, 1, 4, 1)]
            if branch:
                for data, common in zip(tensors, branches[0], strict=True):
                    data[:page].copy_(common[:page])
            branches.append(tensors)

        def allocate(ring, replay=False):
            shape = (2, 5) if replay else (5, 2)
            kv = torch.full((*shape, page, 1, dim), float("nan")).unbind(0 if replay else 1)
            keys = torch.full((5, 1, group_page, dim), float("nan"))
            # The real ring can hold three int64 RoPE axes next to each
            # floating-point key. Preserve that row stride during writes.
            raw = torch.full((2, ring, 1, dim + (6 if with_rope else 0)), float("nan"))
            rope = raw[..., dim:].view(torch.int64) if with_rope else None
            return kv, keys, raw[..., :dim], rope

        def run(storage, branch, start, width=0):
            kv, compressed, raw, rope = storage
            query, key, value, index_q, hidden = branches[branch]
            table = torch.tensor([3, 1, 4] if branch else [3, 2, 0])

            def rotate(h, p):
                if rope is None:
                    return h
                self.assertTrue(((p >= 0) & (p < length)).all(), "stale RoPE position")
                return h * (1 + p[:, :1, None] / length)

            index = NS(compress_ratio=4, index_head_dim=dim,
                       raw_key_cache=NS(key_cache=raw, rope_position_cache=rope,
                                        cache_config=NS(enable_prefix_caching=True)),
                       compressed_key_cache=NS(kv_cache=compressed),
                       project_qk=lambda h, p: (index_q[p], h), normalize_compressed_keys=rotate)
            rows = (table[:, None] * page + torch.arange(page)).flatten()
            groups = (table[:, None] * group_page + torch.arange(group_page)).flatten()
            out = torch.empty_like(query)
            ring = raw.size(1)
            # Poison all old ring data, including a previous request's
            # uncommitted group. No raw key may be read across the hit.
            raw[branch].fill_(float("nan"))
            if rope is not None:
                rope[branch].fill_(2**40)
            cursor = start
            for stop in ([length] if start == 0 else [page + 1, page + 3, page + 9, length]):
                while cursor < stop:
                    end = min(cursor + width, stop) if width else stop
                    sl = slice(cursor, end)
                    pos = torch.arange(cursor, end)
                    args = index, hidden[sl], pos, query[sl], key[sl], value[sl], kv, out[sl]
                    if width:
                        inputs = pos, torch.tensor([branch]), rows[pos], rows, groups
                        qsa_fallback.graph_sparse_paged_qsa(*args, inputs, dim**-0.5, budget)
                    else:
                        main = NS(block_table=table[None], slot_mapping=rows[pos])
                        side = NS(logical_positions=pos, num_actual_tokens=len(pos),
                                  query_start_loc=torch.tensor([0, len(pos)]), block_table=torch.tensor([[branch]]),
                                  slot_mapping=branch * ring + pos % ring)
                        qsa_generic.sparse_paged_qsa(
                            *args, main, side, NS(block_table=table[None]), dim**-0.5, budget)
                    cursor = end
            return out[page:]

        for with_rope in (False, True):
            baseline = [run(allocate(12), branch, 0) for branch in (0, 1)]
            for width in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                for batch in ((False, True) if width > 1 else (False,)):
                    with patch.object(qsa_fallback, "_BATCH_VERIFY", batch), self.subTest(
                        width=width, batch=batch, rope=with_rope
                    ):
                        storage = allocate((max(width, 1) + 6) // 4 * 4, replay=bool(width))
                        run(storage, 0, 0)
                        shared = [x[3].clone() for x in (*storage[0], storage[1])]
                        for branch in (1, 0, 1):
                            actual = run(storage, branch, page, width)
                            torch.testing.assert_close(actual, baseline[branch], atol=1e-6, rtol=1e-5)
                            for ref, tensor in zip(shared, (*storage[0], storage[1]), strict=True):
                                self.assertTrue(torch.equal(ref, tensor[3]))

    def test_incomplete_graph_group_never_writes_a_shared_page(self):
        from qwen4_exp import qsa_fallback as qsa

        page, dim = 16, 8
        table = torch.tensor([3, 1])
        cache = torch.randn(2, 4, page, 1, dim).unbind()
        keys = torch.randn(4, page // 4, 1, dim)
        indexer = NS(compress_ratio=4, compressed_key_cache=NS(kv_cache=keys),
                     raw_key_cache=NS(key_cache=torch.randn(4, 8, 1, dim), rope_position_cache=None,
                                      cache_config=NS(enable_prefix_caching=True)),
                     project_qk=lambda h, p: (h.expand(-1, 4, -1), h),
                     normalize_compressed_keys=lambda h, p: h)
        rows = (table[:, None] * page + torch.arange(page)).flatten()
        group_rows = torch.empty(2 * page // 4, dtype=torch.long)
        original = torch.Tensor.index_copy_
        writes = []

        def record(tensor, axis, indices, data):
            if tensor.data_ptr() == keys.data_ptr():
                writes.extend(indices.tolist())
            return original(tensor, axis, indices, data)

        # Check destinations, even if a write would restore identical bits.
        with patch.object(torch.Tensor, "index_copy_", record):
            for batch in (False, True):
                for width in (1, 2, 3, 4):
                    pos = torch.arange(page, page + width)
                    qsa.refresh_rows(group_rows, torch.arange(len(group_rows)), table, page // 4,
                                     (pos[-1:] + 1) // 4 - 1)
                    x = torch.randn(width, 1, dim)
                    args = pos, torch.tensor([2]), rows[pos], rows, group_rows
                    writes.clear()
                    with patch.object(qsa, "_BATCH_VERIFY", batch):
                        qsa.graph_sparse_paged_qsa(indexer, x, pos, x, x, x, cache, torch.empty_like(x),
                                                   args, dim**-0.5, 8)
                    self.assertTrue(all(i == page // 4 for i in writes), (batch, width, writes))
                    if width == 4:
                        self.assertIn(page // 4, writes)

    def test_only_whole_pages_with_private_ring(self):
        env = helpers("worker/v2/model_runner.py", "_check_qwen4_prefix_layout")

        class Recurrent(NS):
            pass

        env.update(OPTIMIZED=False, MambaSpec=Recurrent, get_group_layer_layouts=lambda x: x,
                   is_circular_kv_cache_spec=lambda s: getattr(s, "ring", False),
                   is_prefix_cacheable=lambda s: getattr(s, "shared", True))
        validate = env["_check_qwen4_prefix_layout"]
        for size in (384, 1152, 2304):
            ring = NS(ring=True, block_size=12, shared=False)
            kv = NS(block_size=size)
            state = Recurrent(block_size=size, mamba_cache_mode="align", num_prefill_checkpoint_blocks=0)
            cache = NS(block_size=size, mamba_cache_mode="align")
            layout = NS(hash_block_size=size, cache_hit_alignment_tokens=size,
                        kv_cache_groups=[{"raw": ring}, {"main": kv, "compressed": kv}, {"gdn": state}])
            validate(cache, layout)
            for obj, name, bad in ((ring, "shared", True), (ring, "block_size", 5),
                                   (kv, "block_size", size // 2), (state, "mamba_cache_mode", "none"),
                                   (state, "num_prefill_checkpoint_blocks", 1), (layout, "hash_block_size", 4),
                                   (layout, "cache_hit_alignment_tokens", 128),
                                   (layout, "kv_cache_groups", layout.kv_cache_groups[1:]),
                                   (layout, "kv_cache_groups", [*layout.kv_cache_groups, {"second": kv}]),
                                   (layout, "kv_cache_groups", [*layout.kv_cache_groups, {"second": ring}])):
                with patch.object(obj, name, bad), self.assertRaises(ValueError):
                    validate(cache, layout)
            with patch.dict(env, {"OPTIMIZED": True}), self.assertRaises(ValueError):
                validate(cache, layout)


class ExpertParallelTest(unittest.TestCase):
    def test_runner_scope(self):
        scope = helpers("worker/v2/model_runner.py", "_validate_config")
        validate = scope["_validate_config"]
        text = dict(model_type="qwen4_exp_text", num_experts=256, num_experts_per_tok=8)
        parallel = dict(tensor_parallel_size=2, enable_expert_parallel=True)
        scope["OPTIMIZED"] = False

        def check(model="ascend", hf=None, **settings):
            config = NS(use_mla=False, hf_text_config=NS(**(hf or text)), quantization=model)
            validate(NS(model_config=config, parallel_config=NS(**(parallel | settings)),
                        kv_transfer_config=None, speculative_config=None))

        for size in (2, 4, 8, 16):
            check(tensor_parallel_size=size)
        for size in (1, 3, 6):
            with self.assertRaises(ValueError):
                check(tensor_parallel_size=size)
        for settings in (dict(enable_eplb=True), dict(model=None),
                         dict(hf=text | {"num_experts_per_tok": 1}),
                         dict(hf=text | {"num_experts": 0}), dict(hf=text | {"model_type": "other"})):
            with self.assertRaises(ValueError):
                check(**settings)
        with self.assertRaises(NotImplementedError):
            check(data_parallel_size=2)
        scope["OPTIMIZED"] = True
        with self.assertRaises(ValueError):
            check()
        check(enable_expert_parallel=False)

    def test_local_map_and_mask(self):
        route = helpers("fused_moe/token_dispatcher.py", "_local_expert_routes")["_local_expert_routes"]
        gen = torch.Generator().manual_seed(310)
        ids = torch.rand(129, 256, generator=gen).topk(8).indices
        ids[0] = torch.arange(8)
        weights = torch.randn(ids.shape, generator=gen).softmax(-1).half()
        for world in (2, 4, 8, 16):
            for order in (torch.arange(256), torch.randperm(256, generator=gen)):
                parts = []
                for owned in order.chunk(world):
                    table = torch.full((256,), -1, dtype=torch.int32)
                    table[owned] = torch.arange(len(owned), dtype=torch.int32)
                    local_weights, local_ids = route(weights, ids, table)
                    active = table[ids] >= 0
                    self.assertEqual(local_ids.dtype, torch.int32)
                    self.assertTrue(torch.all((local_ids >= 0) & (local_ids < len(owned))))
                    self.assertTrue(torch.equal(owned[local_ids.long()][active], ids[active]))
                    self.assertTrue(torch.equal(local_weights, weights * active))
                    self.assertFalse(local_ids[~active.any(-1)].any())
                    parts.append(local_weights.float() * (1 + owned[local_ids.long()]))
                torch.testing.assert_close(sum(parts), weights.float() * (1 + ids), atol=0, rtol=0)

    def test_ep_rejects_stale_dispatcher_before_loading_experts(self):
        scope = helpers("quantization/methods/w8a8_dynamic.py", "__init__")
        cfg = NS(model_config=NS(dtype=torch.float16), parallel_config=NS(enable_expert_parallel=False))
        scope.update(get_ep_group=lambda: None, get_current_vllm_config=lambda: cfg)
        scope["__init__"](NS())
        cfg.parallel_config.enable_expert_parallel = True
        dispatcher = NS()
        name = "vllm_ascend._310p.fused_moe.token_dispatcher"
        with patch.dict(sys.modules, {name: NS(TokenDispatcherWithAllGather310=dispatcher)}):
            with self.assertRaisesRegex(ValueError, "token_dispatcher"):
                scope["__init__"](NS())
            dispatcher.uses_local_expert_ids = True
            scope["__init__"](NS())

    def test_expert_dispatch_includes_unquantized_draft(self):
        # A W8A8 target can have FP16 MTP experts. Exercise both at the
        # actual dispatch boundary, including a rank with no local routes.
        scope = helpers("fused_moe/token_dispatcher.py", "_local_expert_routes", "token_dispatch")
        calls = []

        def init_routing(x, ids, **kwargs):
            calls.append((ids.clone(), kwargs))
            rows = torch.arange(ids.numel(), dtype=torch.int32)
            counts = torch.bincount(ids.flatten().long(), minlength=kwargs["expert_num"])
            return x, rows, counts.cumsum(0), None

        scope.update(torch_npu=NS(npu_moe_init_routing_v2=init_routing),
                     MoETokenDispatchOutput=NS, MoEAllGatherCombineMetadata=NS)
        dispatch = scope["token_dispatch"]
        ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [8, 65, 96, 127, 128, 130, 176, 255]],
                           dtype=torch.int32)
        x = torch.ones((2, 16), dtype=torch.float16)
        weights = torch.ones_like(ids, dtype=torch.float16)
        layer = NS(num_experts=256, num_experts_local=256, top_k=8)
        routing = NS(expert_map=None, apply_router_weight_on_input=False)
        data = NS(hidden_states=x, topk_weights=weights, topk_ids=ids, routing=routing)
        plain = dispatch(layer, data)
        self.assertIs(plain.combine_metadata.topk_weights, weights)
        self.assertTrue(torch.equal(calls[-1][0], ids))
        for shards in (2, 4, 8, 16):
            count = layer.num_experts_local = 256 // shards
            with self.assertRaises(ValueError):
                dispatch(layer, data)
            routing.expert_map = torch.full((count,), -1, dtype=torch.int32)
            with self.assertRaises(ValueError):
                dispatch(layer, data)
            for rank in range(shards):
                table = torch.full((256,), -1, dtype=torch.int32)
                table[rank * count:(rank + 1) * count] = torch.arange(count, dtype=torch.int32)
                routing.expert_map = table
                with self.assertRaises(ValueError):
                    dispatch(layer, NS(**{**vars(data), "topk_ids": ids[:, :-1]}))
                with self.assertRaises(ValueError):
                    dispatch(layer, NS(**{**vars(data), "hidden_states": x[:1]}))
                for quant_type in ("W8A8_DYNAMIC", "NONE"):
                    data.quant = NS(quant_type=quant_type)
                    result = dispatch(layer, data)
                    sent, kwargs = calls[-1]
                    self.assertEqual(kwargs["expert_num"], count)
                    self.assertIs(kwargs["expert_tokens_num_flag"], True)
                    self.assertEqual(kwargs["expert_tokens_num_type"], 0)
                    self.assertEqual(kwargs["active_expert_range"], [0, count])
                    self.assertEqual(result.group_list_type, 0)
                    self.assertEqual(result.group_list.numel(), count)
                    self.assertTrue(torch.all((sent >= 0) & (sent < count)))
                    mask = table[ids.long()] >= 0
                    self.assertTrue(torch.equal(table[ids.long()][mask], sent[mask]))
                    self.assertTrue(torch.equal(result.combine_metadata.topk_weights, weights * mask))
            routing.expert_map = None
        self.assertEqual(len(calls), 1 + 2 * (2 + 4 + 8 + 16))
        routing.expert_map = table
        with patch.object(scope["torch_npu"], "npu_moe_init_routing_v2",
                          return_value=(x, ids.flatten(), torch.tensor(0), None)):
            with self.assertRaisesRegex(RuntimeError, "cumulative offset"):
                dispatch(layer, data)

    def test_whole_expert_projection_bands(self):
        from qwen4_exp.execution import moe_splits

        for sizes, expected in (([52, 52], (52, 52)), ([1, 3, 4], ()), ([8, 9], (8, 9)),
                                ([81, 52], (81, 52)), ([3, 3, 52, 52], (6, 52, 52))):
            self.assertEqual(moe_splits(sizes, sizes, [True] * len(sizes), expert_parallel=True), expected)
        self.assertEqual(moe_splits([960, 64], [4735, 5137], [True, True], expert_parallel=True), ())


class StableProjectionTest(unittest.TestCase):
    def test_replicated_gate(self):
        from itertools import accumulate
        from unittest.mock import Mock

        scope = helpers("../models/qwen4_exp/model.py", "_install_scalar_gate", "_gate_segments")
        segments = scope["_gate_segments"]

        def layout(*lengths):
            ends = [0, *accumulate(lengths)]
            plan = [NS(query_start=a, query_end=b) for a, b in zip(ends, ends[1:])]
            return segments({"other": None, "attention": NS(qsa_request_plan=plan)}, ends[-1])

        self.assertFalse(segments(None, 159))
        self.assertFalse(layout(159))
        self.assertFalse(layout(512, 512))
        self.assertFalse(segments({"g": NS(qsa_request_plan=[NS(query_start=1, query_end=2),
                                                             NS(query_start=2, query_end=129)])}, 129))
        self.assertEqual(layout(3, 52, 52, 52), ((0, 159, True),))
        self.assertEqual(layout(3, 960), ((0, 3, True), (3, 963, False)))
        self.assertEqual(layout(*([128] * 9)), ((0, 1024, True), (1024, 1152, True)))
        rng = torch.Generator().manual_seed(310)
        x = torch.randn(2051, 2048, generator=rng).half()
        w = torch.randn(1, 2048, generator=rng).half()
        reference = (x.float() * w.float()).sum(-1, keepdim=True).half()
        for stable in (False, True):
            scope["STABLE_BATCH"] = stable
            native = Mock(return_value=(object(), None))
            scope["_gate_layout"] = lambda n: layout(*([1] * n))
            gate = NS(forward=native, weight=w, bias=None)
            scope["_install_scalar_gate"](gate)
            for n in (1, 52, 110, 128, 129, 159, 1024, 1025, 2051):
                if not stable and n > 128:
                    self.assertIs(gate.forward(x[:n]), native.return_value)
                else:
                    y, bias = gate.forward(x[:n])
                    self.assertIsNone(bias)
                    torch.testing.assert_close(y, reference[:n], atol=0, rtol=0)
            self.assertEqual(native.call_count, 0 if stable else 5)
            for other in (x[:52].float(), x[:52, :1024], x[:52, None]):
                self.assertIs(gate.forward(other), native.return_value)
            scope["_gate_layout"] = lambda n: layout(n)
            self.assertIs(gate.forward(x[:1024]), native.return_value)
            gate.bias = torch.tensor(1.0)
            self.assertIs(gate.forward(x[:52]), native.return_value)

        scope["STABLE_BATCH"] = True
        scope["_gate_layout"] = lambda n: layout(3, 960, 52)
        gate = NS(forward=lambda a: (a[:, :1], None), weight=w, bias=None)
        scope["_install_scalar_gate"](gate)
        y, _ = gate.forward(x[:1015])
        want = torch.cat((reference[:3], x[3:963, :1], reference[963:1015]))
        torch.testing.assert_close(y, want, atol=0, rtol=0)

    def test_moe_dispatch_shapes(self):
        from qwen4_exp.execution import moe_splits
        paths = helpers("quantization/methods/w8a8_dynamic.py", "_dispatch_segments")
        split = paths["_dispatch_segments"]
        for lengths in ([0, 3], [4, -1], [43], [1, 7], [52, 52], [128, 1024]):
            self.assertEqual(moe_splits(lengths, lengths, [True] * len(lengths)), ())
        for lengths, totals, active, expected in (
            ([960, 64], [4735, 5137], [True, True], ()),
            ([960, 64], [4735, 64], [True, True], (960, 64)),
            ([64, 64], [4735, 5137], [True, True], ()),
            ([3, 960, 64, 52], [3025, 4735, 5137, 52], [False, True, True, True], (3, 1024, 52)),
            ([3, 52, 52, 52], [3025, 52, 52, 52], [False, True, True, True], (3, 104, 52)),
        ):
            self.assertEqual(moe_splits(lengths, totals, active), expected)
        for lengths, sizes in (
            ([3, 52, 52, 52], (3, 104, 52)), ([8, 8, 8, 8], (8, 8, 8, 8)),
            ([3, 3, 3, 3], (6, 6)), ([7, 9, 118, 1, 1, 1], (7, 127, 3)),
            ([3, 43, 1024, 128, 4], (3, 43, 1152, 4)), ([64, 64], (64, 64)),
        ):
            self.assertEqual(moe_splits(lengths, lengths, [True] * len(lengths)), sizes)
            calls = []

            def dispatch(layer, x, w, ids):
                self.assertIs(layer, fake)
                calls.append(x.shape[0])
                return NS(routed_out=x * w + ids, before_dispatch_evt=len(calls),
                          before_gmm2_evt=len(calls), before_combine_evt=len(calls),
                          shared_activation_overlap_start_evt=len(calls),
                          expert_tokens=ids.bincount(minlength=16).cumsum(0))

            fake = object()
            x = torch.arange(sum(sizes)).float()
            w, k = x.flip(0), (x.long() * 17 % 13)
            out = split(dispatch, fake, x, w, k, sizes)
            self.assertEqual(tuple(calls), sizes)
            self.assertTrue(torch.equal(out.routed_out, x * w + k))
            self.assertEqual(out.before_dispatch_evt, 1)
            self.assertEqual(out.shared_activation_overlap_start_evt, len(sizes))
            self.assertEqual(out.before_combine_evt, len(sizes))
            self.assertTrue(torch.equal(out.expert_tokens, k.bincount(minlength=16).cumsum(0)))


class DraftGraphTest(unittest.TestCase):
    def test_replay_skips_host_lengths(self):
        scope = helpers("worker/v2/spec_decode/mtp_speculator.py", "_multi_step_decode")
        scope.update(get_async_mtp_commit=lambda: None, CUDAGraphMode=NS(FULL=1, NONE=0))
        descriptor = NS(cg_mode=0, num_tokens=1, num_reqs=1)
        graph = NS(graph=object())
        steps = []
        spec = NS(_draft_pages=object(), _draft_graphs={1: graph}, advance_draft_positions=True,
                  _set_draft_step=steps.append)

        def generate(*args, **kwargs):
            self.assertIs(spec._next_graph, graph)
            self.assertEqual(args, (1, 1, None, None, None))
            self.assertEqual(kwargs["num_speculative_steps"], k)

        # The fake spec has no host lengths, input metadata or index mapping.
        spec._generate_draft = generate
        for k in range(2, 8):
            steps.clear()
            scope["_multi_step_decode"](spec, 1, False, descriptor, None, None, k)
            self.assertEqual(steps, list(range(1, k)))
            self.assertIsNone(spec._next_graph)

        def abort(*args, **kwargs):
            raise RuntimeError("interrupted")

        spec._generate_draft = abort
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            scope["_multi_step_decode"](spec, 1, False, descriptor, None, None, 2)
        self.assertIsNone(spec._next_graph)

    def test_draft_eager_metadata_after_rejection(self):
        scope = helpers("worker/v2/spec_decode/mtp_speculator.py", "_multi_step_decode")
        scope.update(get_async_mtp_commit=lambda: None, CUDAGraphMode=NS(FULL=1, NONE=0))
        lengths = torch.tensor([31, 47, 0], dtype=torch.int32)
        descriptor = NS(cg_mode=0, num_tokens=2, num_reqs=2)
        steps, bounds = [], []

        def metadata(**kwargs):
            bounds.append(kwargs["seq_lens_cpu_upper_bound"])
            return {}

        spec = NS(_draft_pages=None, advance_draft_positions=True,
                  _last_num_rejected_cpu=torch.tensor([3, 1]), _device_second_draft=False,
                  input_buffers=NS(positions=torch.arange(2), query_start_loc=torch.arange(3)),
                  idx_mapping=torch.arange(2), _compute_draft_slot_mappings=lambda *a: {},
                  _set_draft_step=steps.append, _build_draft_attn_metadata=metadata,
                  _generate_draft=lambda *a, **kw: None)
        scope["_multi_step_decode"](spec, 2, False, descriptor, None, lengths, 4)
        self.assertEqual(steps, [1, 2, 3])
        self.assertEqual(len(bounds), 3)
        self.assertTrue(all(x is bounds[0] for x in bounds))
        self.assertEqual(bounds[0].tolist(), [28, 46, 0])
        self.assertEqual(lengths.tolist(), [31, 47, 0])

    def test_eligibility(self):
        from qwen4_exp.draft_graph import eligible

        for k in range(1, 8):
            batch = dict(num_tokens=k + 1, num_tokens_after_padding=k + 1, is_dummy=False, num_reqs=1,
                         num_reqs_after_padding=1, num_draft_tokens_per_req=[k], is_prefilling_np=[False])
            for width in (1, k + 1):
                self.assertTrue(eligible(NS(**batch), k, width))
                for change in (dict(num_tokens=k), dict(num_reqs=2), dict(num_reqs_after_padding=2),
                               dict(is_dummy=True), dict(is_prefilling_np=[True]), dict(num_tokens_after_padding=k+2),
                               dict(num_draft_tokens_per_req=None), dict(num_draft_tokens_per_req=[k - 1])):
                    self.assertFalse(eligible(NS(**(batch | change)), k, width))
            self.assertFalse(eligible(NS(**batch), k, k + 2))

    def test_live_pages(self):
        from qwen4_exp.draft_graph import PageRows
        from qwen4_exp.qsa_fallback import refresh_rows

        for size, length in ((5, 13), (288, 16384), (1152, 65536)):
            plan = PageRows(length, size, "cpu")
            address = plan.rows.data_ptr()
            for last in (0, size - 1, size, length - 1, size - 2):
                # Only the current request's allocated pages are available.
                pages = torch.arange(last // size + 1, dtype=torch.int32).flip(0) + 5
                limit = torch.tensor([last])
                ref = torch.empty_like(plan.rows)
                for _ in range(2):
                    refresh_rows(ref, plan.columns, pages, size, limit)
                    plan.refresh(pages, limit)
                    self.assertEqual(plan.rows.data_ptr(), address)
                    torch.testing.assert_close(plan.rows, ref, rtol=0, atol=0)
                    pages.add_(3)

    def test_target_page_refresh(self):
        from qwen4_exp.qsa_fallback import refresh_rows

        layouts = {}
        original = torch.Tensor.index_select
        for length, size in ((1, 256), (19, 8), (19, 4), (9216, 384), (65536, 1152),
                             (65536, 640), (65536, 256), (16384, 288), (16384, 96)):
            columns = torch.arange(length)
            dest = torch.empty_like(columns)
            address = dest.data_ptr()
            for end in (0, size - 1, size, length - 1, length // 2, 1, 0):
                last = torch.tensor([min(end, length - 1)])
                count = int(last[0]) // size + 1
                # Exactly the allocated prefix. Change owners in place,
                # then replace the table and rewind after a rejection.
                table = torch.arange(count * 2, dtype=torch.int32).flip(0)[::2]
                reads = []

                def record(tensor, dim, indices):
                    if tensor is table:
                        reads.append(indices.numel())
                    return original(tensor, dim, indices)

                for _ in range(2):
                    ref = torch.empty_like(dest)
                    refresh_rows(ref, columns, table, size, last)
                    with patch.object(torch.Tensor, "index_select", record):
                        refresh_rows(dest, columns, table, size, last, layouts=layouts)
                    self.assertEqual(dest.data_ptr(), address)
                    self.assertTrue(torch.equal(dest, ref))
                    table.add_(13)
                self.assertEqual(reads, [(length + size - 1) // size] * 2)
        self.assertEqual(len(layouts), 9)

    def test_replay_refreshes_after_rejection(self):
        from qwen4_exp.draft_graph import DraftGraph
        from unittest.mock import Mock

        raw = NS(key_cache=torch.empty(4, 8, 1, 16), rope_position_cache=None)
        groups = NS(kv_cache=torch.empty(9, 1, 2, 16))
        layer = NS(kv_cache=torch.empty(2, 9, 8, 1, 16).unbind(),
                   indexer=NS(raw_key_cache=raw, compressed_key_cache=groups))
        buffers = NS(positions=torch.zeros(3), input_ids=torch.zeros(3), seq_lens=torch.zeros(1, dtype=torch.int32))
        spec = NS(max_model_len=23, input_buffers=buffers, hidden_states=torch.zeros(3, 16))
        with patch.object(torch, "npu", NS(Stream=Mock()), create=True):
            graph = DraftGraph(spec, layer, 1)
        graph.graph = Mock()
        graph.reused = True
        pages = (torch.tensor([5, 7, 2]), torch.tensor([3]), torch.tensor([6, 4, 8]))
        for pos in (7, 8, 9, 7, 8, 15, 16, 22, 0):
            buffers.seq_lens.fill_(pos + 1)
            graph.replay_next(spec, pages)
            self.assertEqual(graph.positions.item(), pos)
            self.assertEqual(graph.raw_page.item(), 3)
            self.assertEqual(graph.slots.item(), pages[0][pos // 8] * 8 + pos % 8)
            last = max(0, (pos + 1) // 4 - 1)
            self.assertEqual(graph.groups.rows[-1], pages[2][last // 2] * 2 + last % 2)
        self.assertEqual(graph.graph.replay.call_count, 9)
        buffers.input_ids = buffers.input_ids.clone()
        with self.assertRaisesRegex(RuntimeError, "storage changed"):
            graph.replay_next(spec, pages)
        self.assertEqual(graph.graph.replay.call_count, 9)

    def test_verify_capture_and_page_replacement(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from qwen4_exp.draft_graph import DraftGraph

        raw = NS(prefix="raw", key_cache=torch.empty(4, 8, 1, 16), rope_position_cache=None)
        groups = NS(prefix="groups", kv_cache=torch.empty(9, 1, 2, 16))
        layer = NS(layer_name="main", kv_cache=torch.empty(2, 9, 8, 1, 16).unbind(),
                   indexer=NS(raw_key_cache=raw, compressed_key_cache=groups))
        buffers = NS(positions=torch.arange(4), input_ids=torch.zeros(4))
        spec = NS(max_model_len=23, input_buffers=buffers, hidden_states=torch.zeros(4, 16))
        npu = NS(Stream=Mock(), current_stream=Mock(), NPUGraph=Mock(), graph=lambda *a, **kw: nullcontext())
        pages = (torch.tensor([[5, 7, 2]]), torch.tensor([[3]]), torch.tensor([[6, 4, 8]]))
        info = dict(main=NS(num_actual_tokens=4, block_table=pages[0], slot_mapping=torch.arange(40, 44)),
                    raw=NS(num_actual_tokens=4, block_table=pages[1], logical_positions=torch.arange(4)),
                    groups=NS(block_table=pages[2]))
        forward = Mock(return_value=(torch.zeros(4, 16), torch.ones(4, 16)))
        with patch.object(torch, "npu", npu, create=True):
            graph = DraftGraph(spec, layer, 4)
            for i in range(3):
                self.assertIs(graph.run(spec, forward, info, None), forward.return_value)
                self.assertEqual(graph.graph is None, i < 2)
                self.assertFalse(hasattr(info["main"], "qsa_310_long_graph_inputs"))
            captured = forward.call_args.args[1]["main"].qsa_310_long_graph_inputs
            addresses = [x.data_ptr() for x in captured]
            new = tuple(t.clone().add_(1) for t in captured)
            info["main"].qsa_310_long_graph_inputs = new
            info["main"].block_table = torch.tensor([[6, 8, 1]])
            graph.run(spec, forward, info, None)
            self.assertEqual(spec._draft_pages[0].tolist(), [6, 8, 1])
            self.assertEqual(addresses, [x.data_ptr() for x in captured])
            for dst, src in zip(captured, new, strict=True):
                self.assertNotEqual(dst.data_ptr(), src.data_ptr())
                torch.testing.assert_close(dst, src)
            self.assertEqual(forward.call_count, 3)
            self.assertEqual(graph.graph.replay.call_count, 2)
            info["raw"].num_actual_tokens = 3
            with self.assertRaisesRegex(RuntimeError, "unpadded"):
                graph.run(spec, forward, info, None)


def argmax_fixture():
    """Bind the pinned image's argmax code, replacing projection and transport only."""
    import ast
    import importlib.util
    package = Path(importlib.util.find_spec("vllm").origin).parent
    source = package / "model_executor/layers/logits_processor.py"
    module = ast.parse(source.read_text())
    cls = next(c for c in module.body if isinstance(c, ast.ClassDef) and c.name == "LogitsProcessor")
    module.body = [f for f in cls.body if isinstance(f, ast.FunctionDef)
                   and f.name in ("_mask_outside_vocab", "get_top_tokens")]
    scope = {"torch": torch}
    exec(compile(module, str(source), "exec"), scope)
    install = helpers("worker/v2/spec_decode/mtp_speculator.py", "_install_local_argmax")["_install_local_argmax"]

    def bind(tp, rank, width, target, gather):
        start = rank * width
        head = NS(weight=NS(device=NS(type="npu")), tp_size=tp,
                  shard_indices=NS(org_vocab_start_index=start,
                                   num_org_vocab_padding=2 if rank == tp - 1 else 0))
        proc = NS(org_vocab_size=width * tp - 3, scale=1., soft_cap=None)
        proc._mask_outside_vocab = scope["_mask_outside_vocab"].__get__(proc)
        proc.get_top_tokens = scope["get_top_tokens"].__get__(proc)
        proc._apply_head = lambda layer, x, bias: x.clone()
        draft_model = NS(lm_head=head, logits_processor=proc)
        install(draft_model, target, tp)

        scope["tensor_model_parallel_all_gather"] = gather
        return head, draft_model

    return install, bind


class PrecisionTest(unittest.TestCase):
    def test_local_draft_argmax(self):
        install, bind = argmax_fixture()
        target = NS()
        for tp in (2, 4, 8, 16):
            width = 248320 // tp
            # Include a global tie, a local tie, high token IDs and invalid
            # rows with a higher score than the correct last-shard winner.
            scores = torch.full((4, width * tp), -5., dtype=torch.float16)
            scores[0, [3, width]] = 5
            scores[1, [width + 3, width + 4]] = 4
            scores[2, -4] = 3
            scores[:, -3:] = 10
            expected = scores[:, :-3].argmax(-1)
            pairs = []
            for rank, shard in enumerate(scores.split(width, dim=-1)):
                def gather(pair, dim):
                    self.assertEqual(pair.dtype, torch.float32)
                    self.assertEqual(pair.shape, (4, 2))
                    pairs.append(pair)
                    return torch.cat(pairs + [pair] * (tp - len(pairs)), dim)

                head, draft_model = bind(tp, rank, width, target, gather)
                ids = draft_model.get_top_tokens(shard)
            torch.testing.assert_close(ids, expected)
            self.assertFalse(hasattr(target, "get_top_tokens"))
            self.assertFalse(hasattr(head, "get_top_tokens"))
            with self.assertRaises(ValueError):
                install(draft_model, draft_model, tp)
            with self.assertRaises(ValueError):
                install(draft_model, target, tp + 1)
            head.weight.device.type = "cpu"
            with self.assertRaises(RuntimeError):
                install(draft_model, target, tp)

    def test_second_draft_inputs(self):
        prepare = helpers("worker/v2/spec_decode/mtp_speculator.py",
                          "_prepare_second_draft")["_prepare_second_draft"]
        buf = NS(input_ids=torch.full((6,), -1, dtype=torch.int32),
                 seq_lens=torch.full((6,), -1, dtype=torch.int32),
                 query_start_loc=torch.full((7,), -1, dtype=torch.int32))
        offsets = torch.arange(7, dtype=torch.int32)
        # Reuse dirty buffers, including a non-contiguous column of draft IDs.
        for n, advance in ((4, True), (1, True), (3, False), (2, True)):
            buf.positions = torch.tensor([31, 15, 62, 63, 90, 91])
            before = buf.positions.clone()
            sample = torch.arange(6)
            lens = torch.tensor([32, 17, 64, 64], dtype=torch.int32)
            rejected = torch.tensor([0, 1, 2, 0], dtype=torch.int32)
            ids = torch.arange(8).reshape(4, 2)[:n, 0]
            prepare(buf, ids, lens, rejected, sample, 64, advance, offsets)
            expected = [min(int(lens[i] - rejected[i]) + advance, 64) for i in range(n)]
            self.assertEqual(buf.input_ids[:n].tolist(), ids.tolist())
            self.assertEqual(buf.seq_lens.tolist(), expected + [0] * (6 - n))
            self.assertEqual(buf.query_start_loc.tolist(), [min(i, n) for i in range(7)])
            self.assertEqual(sample.tolist(), [i + (i < n) for i in range(6)])
            if advance:
                before[:n] = (before[:n] + 1).clamp_max(63)
            torch.testing.assert_close(buf.positions, before)

    def test_second_draft_slots(self):
        slots = helpers("worker/v2/spec_decode/mtp_speculator.py",
                        "_second_draft_slots", "_single_draft_pages")["_second_draft_slots"]
        # Already gathered in batch order, with two cache layouts and a disabled group.
        pages = torch.tensor([[9, 3, 6], [7, 2, 8], [5, 1, 4]], dtype=torch.int32)
        tables = NS(slot_mappings=torch.full((3, 6), 99, dtype=torch.int32),
                    input_block_tables=[pages, pages.flip(0), pages[:, :1]],
                    kernel_block_sizes=[8, 16, 1], _slot_mapping_enabled=[True, True, False])
        result = slots(tables, torch.tensor([7, 2, -1]), torch.tensor([8, 17, -1]), 4, -1, 24)
        self.assertEqual(result.tolist(), [[24, 65, -1, -1], [88, 33, -1, -1], [-1] * 4])
        self.assertTrue((tables.slot_mappings[:, 4:] == 99).all())
        self.assertEqual(slots(tables, torch.tensor([4]), torch.tensor([7]), 2, -1, 8).tolist(),
                         [[79, -1], [87, -1], [-1, -1]])
        with self.assertRaisesRegex(ValueError, "capacity"):
            slots(tables, torch.tensor([1]), torch.tensor([7]), 7, -1, 24)

    def test_second_draft_paged_reference(self):
        slots = helpers("worker/v2/spec_decode/mtp_speculator.py",
                        "_second_draft_slots", "_single_draft_pages")["_second_draft_slots"]
        sizes = [8, 1152, 65536, 65536, 128, 128]
        enabled = [False, True, True, True, True, True]
        lengths = [1, 8, 1151, 1152, 1153, 32768, 65535, 65536]
        pos = torch.tensor(lengths) - 1
        req = torch.tensor([4, 3, 5, 6, 1, 2, 0, 7])
        tables = NS(slot_mappings=torch.full((len(sizes), 12), 99, dtype=torch.int32),
                    input_block_tables=[], kernel_block_sizes=sizes, _slot_mapping_enabled=enabled)
        expected = torch.full((len(sizes), 10), -1, dtype=torch.int32)
        for group, size in enumerate(sizes):
            width = (65536 + size - 1) // size
            src = torch.arange(8 * width, dtype=torch.int32).view(8, width).flip(1) + group
            tables.input_block_tables.append(src[req])
            if enabled[group]:
                for row, (r, p) in enumerate(zip(req.tolist(), pos.tolist())):
                    expected[group, row] = int(src[r, p // size]) * size + p % size
        torch.testing.assert_close(slots(tables, req, pos, 10, -1, 65536), expected)

    def test_second_draft_slot_refresh(self):
        ns = helpers("worker/v2/spec_decode/mtp_speculator.py",
                     "_second_draft_slots", "_single_draft_pages")
        pages = [torch.tensor([[0]], dtype=torch.int32), torch.tensor([[6, 2, 5]], dtype=torch.int32),
                 torch.tensor([[3]], dtype=torch.int32)]
        tables = NS(slot_mappings=torch.full((3, 3), 77, dtype=torch.int32),
                    input_block_tables=pages, kernel_block_sizes=[1, 8, 24],
                    _slot_mapping_enabled=[False, True, True], _table_version=1,
                    _gather_cache_result=tuple(pages))

        def lookup(pos, req=3):
            return ns["_second_draft_slots"](
                tables, torch.tensor([req]), torch.tensor([pos]), 1, -1, 24).flatten().tolist()

        self.assertEqual(lookup(7), [-1, 55, 79])
        previous = tables._qwen4_draft_pages
        self.assertEqual(lookup(8), [-1, 16, 80])
        self.assertIs(previous, tables._qwen4_draft_pages)
        self.assertEqual(lookup(-1, -1), [-1, -1, -1])
        pages[1][0, 1] = 4
        tables._gather_cache_result = tuple(pages)
        self.assertEqual(lookup(8, 0), [-1, 32, 80])
        pages[2].zero_()
        tables._table_version += 1
        self.assertEqual(lookup(23), [-1, 47, 23])
        tables.kernel_block_sizes[-1] = 16
        tables._table_version += 1
        self.assertIsNone(ns["_single_draft_pages"](tables, 24))

    def test_router_rounding(self):
        f = helpers("fused_moe/grouped_topk_router.py", "_p96_rounded", "_qwen4_top8")
        rng = torch.Generator().manual_seed(96)
        for n in (3, 255, 256, 1023, 1024, 3863, 4096):
            x = torch.randn(n, 256, generator=rng).half()
            x[0].zero_()
            weights, ids = x.float().softmax(-1).half().topk(8, dim=-1)
            got = f["_qwen4_top8"](x, k=8) if n <= 1024 else f["_p96_rounded"](x)
            self.assertTrue(torch.equal(got[0], weights))
            self.assertTrue(torch.equal(got[1], ids.int()))

    def test_mtp_router_capture_only(self):
        from unittest.mock import Mock

        f = helpers("fused_moe/grouped_topk_router.py", "_p96_rounded", "_qwen4_top8")
        route = f["_qwen4_top8"]
        def native(logits, *, k):
            w, ids = logits.float().softmax(-1).half().topk(k, dim=-1)
            return w, ids.int(), None

        op = Mock(side_effect=native)
        f["torch_npu"] = NS(npu_moe_gating_top_k_softmax=op)
        x = torch.randn(9, 256).half()
        x[0].zero_()
        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: True), create=True):
            for width in range(3, 9):
                op.reset_mock()
                ref = route(x[:width], k=8)
                route(x[:width + 1], k=8, verify_width=width)
                op.assert_not_called()
                got = route(x[:width], k=8, verify_width=width)
                self.assertEqual([c.args[0].shape for c in op.call_args_list], [(1, 256)] * width)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(ref[:2], got[:2])))
            op.reset_mock()
            route(x[:2], k=8, verify_width=3)
            self.assertEqual([c.args[0].shape[0] for c in op.call_args_list], [1, 1])
        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
            op.reset_mock()
            for width in range(3, 9):
                route(x[:width], k=8, verify_width=width)
            op.assert_not_called()

    def test_moe_prefill_guard(self):
        from unittest.mock import Mock

        scope = helpers("quantization/methods/w8a8_dynamic.py", "_project")
        scope["torch_npu"] = native = Mock()
        project = scope["_project"]
        model = "vllm_ascend._310p.models.qwen4_exp"
        args = dict(x=torch.empty(30720, 256, device="meta", dtype=torch.float16),
                    quantized_weight=torch.empty(0), weight_scale=None, group_list=None, quant_mode="pertoken")
        with patch.dict(sys.modules, {model: NS(prefill=prefill)}):
            project(**args)
            with patch.dict(os.environ, QWEN4_PREFILL="p96"), prefill.target_scope():
                project(**args)
            with patch.dict(os.environ, QWEN4_PREFILL="p101"), prefill.target_scope():
                project(**dict(args, x=torch.empty(2, 2048)))
                with self.assertRaises(ValueError):
                    project(**args)
            self.assertEqual(native.npu_quant_grouped_matmul_dequant.call_count, 3)
            medium = dict(args, x=torch.empty(96, 2048, device="meta", dtype=torch.float16))
            project(**medium)
            self.assertEqual(native.npu_quant_grouped_matmul_dequant.call_count, 4)

    @staticmethod
    def gdn_inputs(n, heads):
        keys = torch.zeros(1, n, heads // 2, 128, dtype=torch.float16)
        values = torch.arange(n, dtype=torch.float16).view(1, n, 1, 1).expand(1, n, heads, 128)
        gates = torch.zeros(1, n, heads)
        initial = torch.arange(heads, dtype=torch.float16).view(1, heads, 1, 1).expand(1, heads, 128, 128).clone()
        return dict(q=keys, k=keys, v=values, g=gates, beta=gates.half(), initial_state=initial,
                    cu_seqlens=torch.tensor([0, n], dtype=torch.int32), head_first=False,
                    output_final_state=True, use_qk_l2norm_in_kernel=True)

    def test_gdn_in_place_forward_patch(self):
        class Backend:
            def _forward_core(self):
                pass

        class Patched:
            _forward_core = Backend._forward_core

        class Other:
            def _forward_core(self):
                pass

        scope = helpers("models/qwen4_exp/model_state.py", "_uses_310p_gdn")
        match = scope["_uses_310p_gdn"]
        for tuned in (False, True):
            scope.update(AscendGatedDeltaNetAttention310=Backend, OPTIMIZED=tuned)
            self.assertTrue(match(Backend()))
            self.assertEqual(match(Patched()), not tuned)
            self.assertFalse(match(Other()))
            self.assertFalse(match(object()))

    def test_gdn_short_verify(self):
        pack = helpers("attention/gdn_310.py", "_pack_short_verify")["_pack_short_verify"]
        for width in range(3, 9):
            for lengths in ([2], [width, 2, width - 1]):
                count = len(lengths)
                table = torch.arange(count * (width + 2), dtype=torch.int32).view(count, -1)
                # Simulate noncontiguous, nonmonotone physical pages and
                # separate per-layer strides in a shared cache.
                table = table.flip(1)[:, 1:-1]
                storage = torch.arange(table.numel() * 8 + 64).view(-1, 2, 2, 2)
                state = storage[:, 1]
                before = storage.clone()
                counts = [width] if count == 1 else [1, width, width - 1]
                accepted = torch.tensor(counts, dtype=torch.int32)
                cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
                packed, normalized = pack(state, table, accepted, cu, sum(lengths))
                self.assertEqual(packed.tolist(), [x for row, n in zip(table.tolist(), lengths) for x in row[:n]])
                self.assertEqual(normalized.tolist(), [1] * count)
                self.assertEqual(accepted.tolist(), counts)
                for row, k in zip(table, counts):
                    before[row[0], 1] = before[row[k - 1], 1].clone()
                torch.testing.assert_close(storage, before)

    def test_gdn_tail(self):
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]

        def chunk(**part):
            length = part["v"].size(1)
            chunks.append(length)
            self.assertEqual(part["cu_seqlens"].tolist(), [0, length])
            return part["v"], part["initial_state"] + length

        def step(q, k, v, g, beta, state, cu_seqlens, ssm_state_indices, **kwargs):
            self.assertEqual(tuple(state.shape), (3, heads, 128, 128))
            self.assertEqual(ssm_state_indices.item(), 1)
            self.assertEqual(cu_seqlens.tolist(), [0, 1])
            self.assertEqual(v.shape, (1, 1, heads, 128))
            self.assertEqual(k.shape, (1, 1, heads // 2, 128))
            steps.append(int(v[0, 0, 0, 0]))
            state[1].add_(1)
            return v

        for tp in (2, 4, 8, 16):
            heads = 32 // tp
            for n in (1, 63, 64, 65, 127, 128, 129, 255, 256):
                with self.subTest(tp=tp, n=n):
                    chunks, steps = [], []
                    args = self.gdn_inputs(n, heads)
                    before = args["initial_state"].clone()
                    with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
                        y, state = run(chunk, step, **args)
                    body = n // 64 * 64
                    self.assertEqual(chunks, [body] if body else [])
                    self.assertEqual(steps, list(range(body, n)))
                    torch.testing.assert_close(y, args["v"], atol=0, rtol=0)
                    torch.testing.assert_close(state, before + n, atol=0, rtol=0)
                    self.assertTrue(torch.equal(args["initial_state"], before))

    def test_generic_state_pages(self):
        """Physical block IDs can exceed the live sequence count by a wide margin."""
        from math import prod

        class State:
            pass

        scope = helpers("worker/v2/model_runner.py", "_allocate_kv_cache_tensors")
        scope.update(OPTIMIZED=False, AttentionSpec=type("Attention", (), {}), MambaSpec=State,
                     get_group_layer_layouts=lambda group: group.layouts,
                     get_kv_cache_tensor_layers=lambda tensor: tensor,
                     get_dtype_size=lambda dtype: dtype.itemsize)
        for tp in (2, 4, 8, 16):
            for speculative in (0, 1, 2):
                with self.subTest(tp=tp, speculative=speculative):
                    state = State()
                    state.shapes = ((3 + speculative, 8192 // tp), (32 // tp, 128, 128))
                    state.dtypes = (torch.float16, torch.float16)
                    state.page_size_bytes = sum(prod(shape) * 2 for shape in state.shapes)
                    group = NS(layer_names=["gdn"], layouts={"gdn": state})
                    config = NS(num_blocks=72, kv_cache_groups=[group], kv_cache_tensors=[["gdn"]])
                    runner = NS(device="cpu", cache_config=NS(), attn_groups=[], max_num_reqs=4,
                                vllm_config=NS(parallel_config=NS(tensor_parallel_size=tp)))
                    conv, ssm = scope["_allocate_kv_cache_tensors"](runner, config, {})["gdn"]
                    for value, tensor in enumerate((conv, ssm), 1):
                        self.assertEqual(tensor.shape, (72, *state.shapes[value - 1]))
                        tensor[71].fill_(value)
                        tensor[32].fill_(-value)
                    for value, tensor in enumerate((conv, ssm), 1):
                        self.assertTrue(torch.all(tensor[71] == value))
                        self.assertTrue(torch.all(tensor[32] == -value))
                        self.assertFalse(tensor[:32].any())

    def test_mtp_block_reuse(self):
        f = helpers("kv_block_zeroer.py", "init_meta", "zero_block_ids")
        f["FullAttentionSpec"] = spec_type = type("Spec", (), {"block_size": 16})
        group = NS(kv_cache_spec=spec_type(), kv_cache_group_id=0, layer_names=["kv", "compressed"])
        main = tuple(torch.ones(5, 16, 1, 8) for _ in range(2))
        compressed = torch.ones(5, 1, 4, 8)
        ctx = {"kv": NS(kv_cache=main), "compressed": NS(kv_cache=compressed)}
        zeroer = NS()
        f["init_meta"](zeroer, [group], [[16]], "auto", set(), ctx)
        f["zero_block_ids"](zeroer, [0, 3])
        for tensor in (*main, compressed):
            self.assertFalse(tensor[[0, 3]].any())
            self.assertTrue(tensor[[1, 2, 4]].all())

    def test_ple_decode_rows(self):
        """Compare the real safetensors reader for short batches, including failed hints."""
        import json
        import tempfile
        import numpy as np
        from safetensors import safe_open
        from safetensors.torch import save_file

        ops = helpers("../models/qwen4_exp/ple_embedding.py", "_DecodeRows", "lookup_cpu")
        ops.update(np=np, os=os, json=json, safe_open=safe_open)
        # Equal-sized shards except the last, with two in the same file.
        ends = [13, 26, 35]
        rows = (torch.arange(35 * 16).view(-1, 16) - 120).bfloat16()
        with tempfile.TemporaryDirectory() as folder:
            first, last = [Path(folder) / name for name in ("a.safetensors", "b.safetensors")]
            save_file({"s1": rows[13:26], "s0": rows[:13]}, str(first))
            save_file({"s2": rows[26:]}, str(last))
            table = NS(rows=len(rows), width=16, _cpu_shard_ends=np.array(ends),
                       shards=[(first, "s0", 0, 13), (first, "s1", 13, 26), (last, "s2", 26, 35)],
                       _cpu_shard_files={}, _decode_rows=None)
            ids = torch.tensor([[-1, 0, 0, 12, 13, 25, 26, 34, 35]]).expand(2, -1)
            lookup = ops["lookup_cpu"]
            for prefetch in (False, True):
                reader = ops["_DecodeRows"](table, prefetch)
                try:
                    for dtype in (torch.float16, torch.bfloat16, torch.float32):
                        for start, end in ((0, 35), (3, 26), (26, 40), (1, 3)):
                            table._decode_rows = None
                            reference = lookup(table, ids, start, end, dtype)
                            table._decode_rows = reader
                            actual = lookup(table, ids, start, end, dtype)
                            self.assertTrue(torch.equal(actual, reference))
                    with patch.object(reader, "read", side_effect=AssertionError("bulk lookup")):
                        lookup(table, ids.repeat(10, 1), 0, 35, torch.float16)
                    if prefetch and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                        self.assertEqual(len(reader.hints), len(ends))
                        files = list(reader.files.values())
                        with patch.object(os, "posix_fadvise", side_effect=OSError("unsupported")) as advise:
                            result = lookup(table, ids, 0, 35, torch.bfloat16)
                        advise.assert_called_once()
                        self.assertIsNone(reader.hints)
                        self.assertTrue(all(f.closed for f in files))
                        self.assertTrue(torch.equal(result[0, 1:-1], rows[ids[0, 1:-1]]))
                finally:
                    reader.close()
                self.assertFalse(reader.views)
                self.assertFalse(reader.files)

            # More than one window per shard. Include duplicate rows, guard
            # positions, non-contiguous IDs, and two tensors in one file.
            bulk = ids[:1].repeat(1200, 1).t()
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                for start, end in ((0, 35), (12, 27), (35, 36)):
                    table._decode_rows = None
                    expected = lookup(table, bulk, start, end, dtype)
                    reader = ops["_DecodeRows"](table, True, bulk=True)
                    try:
                        table._decode_rows = reader
                        with patch.object(reader, "hint_rows", wraps=reader.hint_rows) as hints:
                            self.assertTrue(torch.equal(lookup(table, bulk, start, end, dtype), expected))
                        if reader.hints is not None:
                            self.assertEqual(bool(hints.call_count), start < 35)
                            self.assertTrue(all(len(c.args[1]) <= 1024 for c in hints.call_args_list))
                            if start == 0:
                                files = list(reader.files.values())
                                effects = [None, OSError("unsupported")]
                                with patch.object(os, "posix_fadvise", side_effect=effects) as advise:
                                    self.assertTrue(torch.equal(lookup(table, bulk, start, end, dtype), expected))
                                self.assertEqual(advise.call_count, 2)
                                self.assertIsNone(reader.hints)
                                self.assertTrue(all(f.closed for f in files))
                                self.assertTrue(torch.equal(lookup(table, bulk, start, end, dtype), expected))
                    finally:
                        reader.close()
                        table._decode_rows = None

    def test_ple_index_weights(self):
        ops = helpers("../models/qwen4_exp/model.py", "_exact_ple_indices", "_check_loaded_ple_indices")
        restore, check = ops["_exact_ple_indices"], ops["_check_loaded_ple_indices"]
        # Construct two different table sizes that become identical after BF16 rounding.
        multipliers, sizes, offsets = [2**41 + 155, 2**35 + 321], [1027, 1028], [0, 1027]
        prefix = "model.layers.0.ple.ple_embedding."
        config = NS(ple_layer_ids=[1], ngram_vocab_size_base=1024, make_ngram_vocab_size_divisible_by=16)
        table = NS(prefix=prefix + "ngram_embedding", rows=2064)
        embedding = NS(ngram_embedding=NS(_cpu_checkpoint=table), ngram_size=2, ngram_heads=2,
                       unigram_vocab_size=32000, _make_layer_multipliers=lambda **kw: multipliers,
                       _make_vocab_layout=lambda **kw: (sizes, offsets, sum(sizes)))
        layer = NS(ple_dense_layer_id=0, ple_embedding=embedding)
        backbone = NS(config=config, layers=[NS(ple=layer)])
        source = {prefix + "layer_multipliers": torch.tensor(multipliers),
                  prefix + "ngram_heads_vocab_sizes": torch.tensor(sizes),
                  prefix + "ngram_heads_offsets": torch.tensor(offsets)}
        items = [(name, value.bfloat16()) for name, value in source.items()]
        self.assertEqual(*items[1][1].tolist())
        unrelated = ("model.layers.0.other.layer_multipliers", torch.ones(2))
        for data in (items, list(source.items())):
            result = dict(restore(backbone, iter([*reversed(data), unrelated])))
            self.assertIs(result[unrelated[0]], unrelated[1])
            for name, value in source.items():
                self.assertEqual(result[name].dtype, torch.long)
                self.assertTrue(torch.equal(result[name], value))
        for bad in [items[:2], items + items[:1]] + [
            [(items[0][0], value), *items[1:]] for value in (
                torch.zeros(2, dtype=torch.bfloat16), items[0][1].float(), items[0][1][:1],
            )
        ]:
            with self.assertRaises(ValueError):
                list(restore(backbone, iter(bad)))
        expected = {}
        for name, value in restore(backbone, iter(items), expected):
            setattr(embedding, name.removeprefix(prefix), value)
        check(backbone, expected)
        with self.assertRaisesRegex(ValueError, "did not finish"):
            check(backbone, {})
        for name in expected:
            original = getattr(embedding, name)
            for bad in (original + 1, original.bfloat16(), original[:1], None):
                setattr(embedding, name, bad)
                with self.assertRaisesRegex(ValueError, name):
                    check(backbone, expected)
            setattr(embedding, name, original)
        table.rows += 16
        with self.assertRaisesRegex(ValueError, "table size"):
            list(restore(backbone, iter(items)))
        config.ple_layer_ids = [0]
        with self.assertRaisesRegex(ValueError, "single PLE layer"):
            list(restore(backbone, iter(items)))

    def test_pinned_ple_addresses(self):
        """Exercise the image's integer constructors and the 310P lookup without model files."""
        import ast
        import hashlib
        import importlib.util
        import struct

        package = Path(importlib.util.find_spec("vllm").origin).parent
        path = package / "models/qwen4_exp/amd/ple_layer.py"
        module = ast.parse(path.read_text())
        cls = next(c for c in module.body if isinstance(c, ast.ClassDef) and c.name == "Qwen4ExpNGramEmbedding")
        cls.bases = []
        methods = {"_make_layer_multipliers", "_make_vocab_layout", "_is_prime_64", "_nth_prime_after", "_splitmix64"}
        cls.body = [f for f in cls.body if isinstance(f, ast.Assign)
                    or (isinstance(f, ast.FunctionDef) and f.name in methods)]
        module.body = [cls]
        scope = {}
        exec(compile(module, str(path), "exec"), scope)
        embedding = scope[cls.name]()
        prefix = "language_model.model.layers.1.ple.ple_embedding."
        table = NS(prefix=prefix + "ngram_embedding", rows=160003584)
        embedding.ngram_embedding = NS(_cpu_checkpoint=table)
        embedding.ngram_size, embedding.ngram_heads, embedding.unigram_vocab_size = 3, 16, 248320
        config = NS(ple_layer_ids=[2], ngram_vocab_size_base=10000000, make_ngram_vocab_size_divisible_by=512)
        layer = NS(ple_dense_layer_id=0, ple_embedding=embedding)
        backbone = NS(config=config, layers=[None, NS(ple=layer)])
        names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        mult = embedding._make_layer_multipliers(ngram_size=3, unigram_vocab_size=248320, seed=1234,
                                                ple_dense_layer_id=0)
        sizes, offsets, _ = embedding._make_vocab_layout(ngram_vocab_size_base=10000000, ngram_heads=16,
                                                         ple_dense_layer_id=0)
        # SHA-256 of the original Qwen4-35B-A3B int64 buffers, concatenated in names order.
        digest = hashlib.sha256(struct.pack("<35q", *mult, *sizes, *offsets)).hexdigest()
        self.assertEqual(digest, "e5fac3c9bab8aea3d2d050b754550362f29d89ebfc860823f98ca04c0fcfd4c6")
        rounded = [torch.tensor(x).bfloat16() for x in (mult, sizes, offsets)]
        restore = helpers("../models/qwen4_exp/model.py", "_exact_ple_indices")["_exact_ple_indices"]
        loaded = dict(restore(backbone, zip((prefix + key for key in names), rounded)))
        lookup = helpers("models/qwen4_exp/ple.py", "ple_ngram_ids")["ple_ngram_ids"]
        eos = 248044
        tokens = torch.randint(248320, (4096,), generator=torch.Generator().manual_seed(310))
        tokens[:5] = torch.tensor([0, 248319, eos, 1, 2])
        starts = torch.tensor([0, 17, len(tokens)])
        history = torch.tensor([[eos, eos], [7, 8]])
        params = [loaded[prefix + key] for key in names]
        actual = lookup(tokens, starts, history, *params, eos, 8)
        old = lookup(tokens, starts, history, *(x.long() for x in rounded), eos, 8)
        self.assertTrue(all(len(col.unique()) <= 153 for col in old.T))
        self.assertTrue(all(len(col.unique()) > 4000 for col in actual.T))
        # Independent scalar oracle, including EOS and the boundary between packed requests.
        expected = []
        for start, end, (prev2, prev) in zip(starts.tolist(), starts[1:].tolist(), history.tolist()):
            for token in tokens[start:end].tolist():
                pair = token * mult[0] ^ prev * mult[1]
                triple = pair ^ (eos if prev == eos else prev2) * mult[2]
                expected.append([offset + (pair if h < 8 else triple) % sizes[h] for h, offset in enumerate(offsets)])
                prev2, prev = prev, token
        torch.testing.assert_close(actual, torch.tensor(expected), rtol=0, atol=0)
        # Continue one request in a new chunk, including a split immediately after EOS.
        for split, end in ((3, 17), (1024, len(tokens))):
            tail = lookup(tokens[split:end], torch.tensor([0, end - split]),
                          tokens[split - 2:split].reshape(1, 2), *params, eos, 8)
            torch.testing.assert_close(tail, actual[split:end], rtol=0, atol=0)

    def test_ple_verify_dot(self):
        from unittest.mock import Mock

        env = helpers("models/qwen4_exp/ple.py", "_stable_ple_sum", "_ple_sum_splits")
        env.update(MAX_VERIFY_WIDTH=8, batch_splits=Mock(side_effect=AssertionError))
        reduce = env["_stable_ple_sum"]
        plan = env["_ple_sum_splits"]
        # The one-row and whole-batch reductions agree on CPU. Inspect
        # the actual kernel input sizes as well as the result and row order.
        g = torch.Generator().manual_seed(3058)
        x = torch.randn(1044, 4, 2048, generator=g, dtype=torch.float16)
        original = torch.Tensor.sum
        seen = []

        def record(t, *args, **kwargs):
            seen.append((t.shape[0], t.dtype))
            return original(t, *args, **kwargs)

        def check(rows, sizes):
            seen.clear()
            with patch.object(torch.Tensor, "sum", record):
                actual = reduce(x[:rows])
            self.assertEqual(seen, [(n, torch.float32) for n in sizes])
            torch.testing.assert_close(actual, x[:rows].float().sum(dim=-1), atol=0, rtol=0)

        for n in range(1, 9):
            check(n, [2] * (n // 2) + [1] * (n % 2))
        self.assertEqual(plan([100]), ())
        self.assertEqual(plan([0, 7]), ())
        self.assertEqual(plan([4, -1]), ())
        for lengths, sizes in (
            ([3, 1, 1024, 8], [2, 1, 1, 1024, 2, 2, 2, 2]),
            ([8] * 4, [2] * 16),
            ([3, 52, 48], [2, 1, 52, 48]),
        ):
            self.assertEqual(plan(lengths), tuple(sizes))
            env["batch_splits"] = lambda field: plan(lengths)
            check(sum(lengths), sizes)
        env["batch_splits"] = lambda field: (1, 8)
        check(10, [10])  # mismatched or padded metadata
        env["batch_splits"] = lambda field: ()
        check(1024, [1024])

    def test_ple_verify_rollback(self):
        decode = helpers("models/qwen4_exp/ple.py", "ple_graph_decode")["ple_graph_decode"]
        # Qwen4 uses four taps spaced three tokens apart. Include ordinary
        # decode, every accepted prefix and a reused slot with stale values.
        weights = torch.tensor([[1., 2., 3., 4.], [-2., 0., 1., 2.]])
        for dilation in (1, 3):
            size = (weights.shape[1] - 1) * dilation
            for width in range(1, 9):
                for keep in range(1, width + 1):
                    with self.subTest(dilation=dilation, width=width, keep=keep):
                        state = torch.full((2, size + width - 1, 2), 77.)
                        history = torch.zeros(size, 2)
                        for step in (0, 1):
                            x = torch.arange(width * 2).reshape(-1, 2).float() + step * 20
                            if not step:
                                x[keep:] = 99.
                            result = torch.ones_like(x)
                            meta = (torch.tensor([1]), torch.tensor([bool(step)]),
                                    torch.tensor([keep - 1 if step else 0]))
                            decode(x, result, -torch.ones_like(x), state, weights, dilation, meta)
                            seq = torch.cat((history, x))
                            expected = torch.stack([
                                (seq[i:i + size + 1:dilation].T * weights).sum(-1) for i in range(width)
                            ])
                            torch.testing.assert_close(result, (1 + torch.nn.functional.silu(expected)) - 1)
                            torch.testing.assert_close(state[1], seq[1:])
                            self.assertTrue((state[0] == 77).all())
                            history = seq[keep:keep + size].clone()

    def test_gdn_sharded_wy(self):
        """Compare full chunks in the actual pre-kernel layout, including TP8 K2/V4."""
        scope = helpers("ops/fla/chunk_gated_delta_rule.py", "_expand_qk_to_v_heads",
                        "_p29_original", "_compute_kernel_inputs_from_torch_wy")
        gen = torch.Generator().manual_seed(310)
        q, k = (torch.randn(2, 1, 64, 16, 128, generator=gen) * 0.05).half()
        v = torch.randn(1, 64, 32, 128, generator=gen).half()
        g = -torch.rand(1, 64, 32, generator=gen)
        beta = torch.rand(1, 64, 32, generator=gen).half()
        inputs = q, k, v, g, beta
        reference = scope["_p29_original"](*inputs, 64)
        for tp in (4, 8, 16):
            with self.subTest(tp=tp):
                for rank in range(tp):
                    # Repeat a 64-token chunk to hit the 1024-token dispatch boundary.
                    part = [x.chunk(tp, 2)[rank].repeat(1, 16, *([1] * (x.ndim - 2))) for x in inputs]
                    actual = scope["_compute_kernel_inputs_from_torch_wy"](*part, 64)
                    for result, expected in zip(actual, reference, strict=True):
                        want = expected.chunk(tp, 1)[rank]
                        chunks = result.unflatten(2, (16, 64))
                        torch.testing.assert_close(chunks, want.unsqueeze(2).expand_as(chunks), atol=0, rtol=0)

    def test_gdn_sharded_tail(self):
        """Compare concatenated shard states/outputs to one 32-head CPU recurrence."""
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        gen = torch.Generator().manual_seed(310)
        n = 5
        args = self.gdn_inputs(n, 32)
        for name in ("q", "k", "v", "initial_state"):
            args[name] = torch.randn(args[name].shape, generator=gen).half()
        args["beta"] = torch.rand(args["beta"].shape, generator=gen).half()
        args["g"] = -torch.rand(args["g"].shape, generator=gen)

        def advance(q, k, v, g, beta, state):
            q, k = (torch.nn.functional.normalize(x.float(), dim=-1).repeat_interleave(2, dim=2).transpose(1, 2)
                    for x in (q, k))
            decayed = state.float() * g[:, 0, :, None, None].exp()
            delta = (v[:, 0].float() - (decayed * k).sum(-1)) * beta[:, 0, :, None]
            updated = decayed + delta.unsqueeze(-1) * k
            state.copy_(updated)
            return ((updated * q).sum(-1).unsqueeze(1) * (128 ** -0.5)).half()

        def step(q, k, v, g, beta, state, ssm_state_indices, **kwargs):
            slot = ssm_state_indices.item()
            return advance(q, k, v, g, beta, state[slot:slot+1])

        names = ("q", "k", "v", "g", "beta")
        expected = args["initial_state"].clone()
        rows = [advance(*(args[key][:, i:i+1] for key in names), expected) for i in range(n)]
        for tp in (2, 4, 8, 16):
            with self.subTest(tp=tp), patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False),
                                                   create=True):
                shards = []
                for rank in range(tp):
                    part = {k: args[k].chunk(tp, dim=2)[rank] for k in names}
                    part["initial_state"] = args["initial_state"].chunk(tp, dim=1)[rank]
                    shards.append(run(lambda **kw: self.fail("unexpected chunk"), step, **{**args, **part}))
                outputs, states = zip(*shards)
                torch.testing.assert_close(torch.cat(outputs, 2), torch.cat(rows, 1), atol=0, rtol=0)
                torch.testing.assert_close(torch.cat(states, 1), expected, atol=0, rtol=0)

    def test_packed_gdn_tails(self):
        # Total length is aligned, but two independent sequences have tails.
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        inputs = self.gdn_inputs(128, 4)
        initial = torch.arange(4).half()[:, None, None, None].expand(4, 4, 128, 128).clone()
        inputs.update(cu_seqlens=torch.tensor([0, 63, 63, 64, 128]), initial_state=initial.clone())

        def chunk(**part):
            self.assertEqual(part["cu_seqlens"].tolist(), [0, 64])
            return part["v"], part["initial_state"] + 64

        def step(q, k, v, g, beta, state, **kwargs):
            state[1].add_(1)
            return v

        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
            y, states = run(chunk, step, **inputs)
        torch.testing.assert_close(y, inputs["v"])
        torch.testing.assert_close(states, initial + torch.tensor([63, 0, 1, 64]).half()[:, None, None, None])
        torch.testing.assert_close(inputs["initial_state"], initial)

    def test_gdn_tail_opt_in(self):
        import runpy
        from qwen4_exp import execution

        for path in ("tp2", "generic"):
            for mode in ("native", "stable", "replay"):
                for enabled in (None, "0", "1"):
                    with self.subTest(path=path, mode=mode, enabled=enabled), patch.dict(
                        os.environ, QWEN4_PATH=path, QWEN4_TP="2", QWEN4_BATCH_MODE=mode
                    ):
                        os.environ.pop("QWEN4_GDN_TAIL", None)
                        if enabled is not None:
                            os.environ["QWEN4_GDN_TAIL"] = enabled
                        flags = runpy.run_path(execution.__file__)
                        expected = (path == "tp2" or mode in ("stable", "replay")) and enabled == "1"
                        self.assertIs(flags["FUSED_GDN_TAIL"], expected)

    def test_gdn_tail_fallback(self):
        from unittest.mock import Mock

        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        for name, override in (("capture", {}), ("packed", {"cu_seqlens": torch.tensor([0, 32, 65])}),
                               ("heads", {"initial_state": torch.zeros(1, 16, 128, 128, dtype=torch.float16)}),
                               ("dtype", {"initial_state": torch.zeros(1, 8, 128, 128)}),
                               ("gates", {"g": torch.zeros(1, 65, 16)})):
            with self.subTest(name=name):
                args = {**self.gdn_inputs(65, 8), **override}
                chunk, step = Mock(), Mock()
                with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: name == "capture"),
                                  create=True):
                    self.assertIs(run(chunk, step, **args), chunk.return_value)
                chunk.assert_called_once_with(**args)
                step.assert_not_called()


class QSATest(unittest.TestCase):
    def test_device_request_mapping(self):
        mapping = helpers("models/qwen4_exp/patch_metadata.py", "_device_mapping")["_device_mapping"]
        for count in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 64, 257):
            lengths = [0 if i % 4 == 3 else (i * 197 + 3) % 23 for i in range(count)]
            if count > 2:
                lengths[:2] = [0, 0]
            n = sum(lengths)
            starts = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
            expected = torch.searchsorted(starts[1:], torch.arange(n, dtype=torch.int32), right=True)
            out = torch.full((n + 6,), -1, dtype=torch.int32)
            with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host read")):
                result = mapping(starts, out, n, n + 4)
            self.assertEqual(result.data_ptr(), out.data_ptr())
            self.assertTrue(torch.equal(expected, result[:n]))
            self.assertTrue((result[n:] == 0).all() and (out[n + 4:] == -1).all())
        with self.assertRaises(ValueError):
            mapping(starts, out, 5, 4)

    def test_device_metadata_checks_the_current_batch(self):
        from qwen4_exp.qsa_fallback import scheduled_ranges

        batch = NS(pcp=None, num_reqs=2, num_reqs_after_padding=2, num_tokens=7, num_tokens_after_padding=7,
                   query_start_loc_np=[0, 3, 7], num_computed_tokens_np=[4096, 0],
                   num_scheduled_tokens=[3, 4], seq_lens_np=[4099, 4])
        ranges = scheduled_ranges(batch)
        batch.query_start_loc_np[:] = [0, 1, 7]
        self.assertIsNone(scheduled_ranges(batch))
        self.assertEqual([list(r[first:stop]) for first, stop, r in ranges], [[4096, 4097, 4098], [0, 1, 2, 3]])
        batch.query_start_loc_np[:] = [0, 3, 7]
        for field, value in (("num_tokens_after_padding", 8), ("num_reqs_after_padding", 3),
                             ("num_admitted_draft_tokens", object()),
                             ("pcp", object()), ("seq_lens_np", [4098, 4]), ("is_dummy", True)):
            self.assertIsNone(scheduled_ranges(NS(**{**vars(batch), field: value})))

    def test_target_write_indices_expire_before_draft_and_next_step(self):
        from qwen4_exp import qsa_fallback as qsa

        pos = torch.arange(5)
        batch = NS(num_reqs=1, num_reqs_after_padding=1, num_tokens=5, num_tokens_after_padding=5,
                   query_start_loc_np=[0, 5], num_computed_tokens_np=[0],
                   num_scheduled_tokens=[5], seq_lens_np=[5], pcp=None)
        main = NS(block_table=torch.tensor([[1]]), slot_mapping=8 + pos)
        side = NS(num_actual_tokens=5, logical_positions=pos, query_start_loc=torch.tensor([0, 5]),
                  block_table=torch.tensor([[1]]), slot_mapping=4 + pos % 4)
        compressed = NS(block_table=torch.tensor([[1]]))
        layers = [NS(layer_name=name, is_mtp_qsa=draft,
                     indexer=NS(raw_key_cache=NS(prefix=name + ".raw")))
                  for name, draft in (("a", False), ("b", False), ("mtp.test", False), ("draft", True))]
        metadata = {layer.layer_name: main for layer in layers}

        def run(layer, page, value):
            x = torch.full((5, 1, 8), value)
            indexer = layer.indexer
            raw = indexer.raw_key_cache
            raw.key_cache = torch.zeros(3, 4, 1, 8)
            raw.rope_position_cache = None
            groups = torch.zeros(3, 2, 1, 8)
            indexer.compressed_key_cache = NS(kv_cache=groups)
            indexer.compress_ratio, indexer.index_head_dim = 4, 8
            indexer.project_qk = lambda h, p: (h, h)
            indexer.normalize_compressed_keys = lambda h, p: h
            cache = torch.zeros(2, 3, 8, 1, 8)
            y = torch.empty_like(x)
            qsa.sparse_paged_qsa(indexer, x, pos, x, x, x, cache.unbind(), y,
                                 main, side, compressed, 8**-0.5, 8)
            torch.testing.assert_close(y, x)
            self.assertTrue((cache[:, page, :5] == value).all())
            self.assertTrue((groups[page, 0] == value).all())
            self.assertTrue((raw.key_cache[page] == value).all())
            for storage in (cache[0], cache[1], groups, raw.key_cache):
                self.assertFalse(storage[0].any() or storage[3 - page].any())

        with patch.object(qsa, "_live_slots", wraps=qsa._live_slots) as lookup:
            qsa.bind_target_step(batch, metadata, layers)
            run(layers[0], 1, 1.)
            run(layers[1], 1, 2.)
            self.assertEqual(lookup.call_count, 3)
            # Same tensor objects and shapes, different pages after rollback.
            main.block_table.fill_(2)
            side.block_table.fill_(2)
            compressed.block_table.fill_(2)
            main.slot_mapping.add_(8)
            side.slot_mapping.add_(4)
            run(layers[2], 2, 3.)
            run(layers[3], 2, 4.)
            self.assertEqual(lookup.call_count, 9)
            qsa.bind_target_step(batch, metadata, layers)
            run(layers[0], 2, 5.)
            self.assertEqual(lookup.call_count, 12)
            batch.is_dummy = True
            qsa.bind_target_step(batch, metadata, layers)
            self.assertIsNone(main.qsa_310_step)

    def test_scope_and_dispatch(self):
        mode = prefill.tile_mode
        with patch.dict(os.environ, QWEN4_PREFILL="p96"):
            self.assertIsNone(mode(16384, 20480, 0, 4096))
            with self.assertRaises(RuntimeError), prefill.target_scope():
                self.assertEqual(mode(2048, 4096, 2048, 4096), "pv49")
                self.assertEqual(mode(12288, 16384, 0, 4096), "pipe53")
                self.assertEqual(mode(16384, 20480, 0, 4096), "pipe53")
                self.assertEqual(mode(61440, 65280, 0, 3840), "pipe53")
                self.assertEqual(mode(61440, 65536, 0, 4096), "pipe53")
                self.assertEqual(mode(65536, 69632, 0, 4096), "shared")
                self.assertIsNone(mode(2049, 4097, 0, 2048))
                raise RuntimeError("abort prefill")
            self.assertIsNone(mode(16384, 20480, 0, 4096))

    def test_tp2_groups(self):
        for n in (3840, 4096):
            def select(i, end):
                return torch.arange(i, end, dtype=torch.int32)[:, None].expand(end - i, 512)

            def gather(buf, local, group):
                for rank in range(2):
                    pieces = [select(i, i + 32) for lo, hi in prefill.rank_ranges(n, rank) for i in range(lo, hi, 32)]
                    part = torch.cat(pieces)
                    if rank == 0:
                        torch.testing.assert_close(part, local)
                    buf.chunk(2)[rank].copy_(part)

            group = NS(get_tp_group=lambda: NS(device_group=object()))
            with patch.dict(sys.modules, {"vllm.distributed": group}), \
                    patch.object(torch.distributed, "get_world_size", return_value=2), \
                    patch.object(torch.distributed, "get_rank", return_value=0), \
                    patch.object(torch.distributed, "all_gather_into_tensor", gather):
                result = torch.cat(prefill.shared_groups(n, select))
                wide = torch.cat(prefill.shared_groups(n, select, width=128))
                torch.testing.assert_close(wide, result)
            torch.testing.assert_close(result[:, 0], torch.arange(n, dtype=torch.int32))

    def test_generic_prefill_skips_tp2_kernels(self):
        tile = NS(ndim=5, dtype=torch.float32, device=NS(type="npu"),
                  is_contiguous=lambda: True, data_ptr=lambda: 32)
        for n in (1024, 3840, 4096):
            tile.shape = (1, 16, n // 64, 64, 64)
            for mode in ("p96", "p96-base", "p101", "generic", "eager"):
                with patch.dict(os.environ, QWEN4_PREFILL=mode), prefill.target_scope():
                    tuned = mode in ("p96", "p96-base", "p101")
                    self.assertEqual(bool(prefill.wy_eligible(tile)), tuned)
                    self.assertEqual(prefill.tile_mode(4096, 4096+n, 0, n) is not None, tuned)

    def test_generic_hc_local_rows(self):
        with patch.object(prefill, "GENERIC_HC", True), patch.dict(os.environ, QWEN4_PREFILL="generic"), \
                prefill.target_scope():
            for rows in (0, 2, 8, 64, 127, 129, 960, 4097, 4224):
                self.assertFalse(prefill.row_hc(rows))
            for rows in range(128, 4097, 128):
                self.assertTrue(prefill.row_hc(rows))
            self.assertFalse(prefill.optimized())
            self.assertFalse(prefill.moe_enabled())
            self.assertIsNone(prefill.tile_mode(4096, 8192, 0, 4096))

    def test_aligned_prefill(self):
        for mode in ("p96-base", "p96", "p101"):
            with patch.dict(os.environ, QWEN4_PREFILL=mode), prefill.target_scope():
                self.assertEqual(prefill.moe_enabled(), mode == "p101")
                self.assertEqual(prefill.row_hc(1920), mode != "p96-base")
                self.assertEqual(prefill.row_hc(1024), mode != "p96-base")
                self.assertEqual(prefill.tile_mode(4096, 8192, 0, 4096), "pipe53")
                self.assertEqual(prefill.tile_mode(65536, 69632, 0, 4096), "shared")
                with patch.object(prefill, "_kernel", return_value=lambda *args: None):
                    q = torch.zeros(256, 256, dtype=torch.float16)
                    scores = prefill.sparse_qk(q, q, q)
                    self.assertEqual(scores.shape, (32, 8, 2064))
                    prefill.apply_pv("pipe53", scores, q, q, q)
            self.assertFalse(prefill.optimized())

    def test_selector_visibility(self):
        # Query row 0 can see only 512 complete groups. Later rows see more.
        q = torch.ones(128, 1, 1)
        k = torch.arange(544, dtype=torch.float32).view(-1, 1)
        logical = list(range(2048, 2176))
        seen = (torch.tensor(logical) + 1) // 4
        def local(n, select, width):
            self.assertEqual(width, 128)
            return select(0, n)
        with patch.dict(os.environ, QWEN4_PREFILL="p96"), prefill.target_scope(), \
                patch.object(prefill, "shared_groups", local):
            for _ in range(2):
                ids = prefill.select_groups(q, k, seen, torch.arange(544), logical, 128)
                expected = seen[:, None] - 512 + torch.arange(512)
                torch.testing.assert_close(ids.long().sort().values, expected)
        self.assertIsNone(prefill._target.get())

    def test_draft_tail_excludes_final_and_padded(self):
        b = NS(num_reqs=1, num_reqs_after_padding=1, num_tokens=4096, num_tokens_after_padding=4096,
               num_draft_tokens=0, is_prefilling_np=[True], num_scheduled_tokens=[4096],
               query_start_loc_np=[0,4096], num_computed_tokens_np=[4096], prefill_len_np=[8193],
               seq_lens_np=[8192])
        spec = NS(input_batch=b, num_speculative_steps=1, pcp_manager=None, _eplb_dummy_run=False, use_dcp=False)
        args = ([0, 4096], list(range(4096, 8192)), True, 0, 4096)
        with draft.tail_scope(spec):
            self.assertEqual(draft.query_start(*args), 4064)
            with self.assertRaises(ValueError):
                draft.query_start(*args)
        self.assertEqual(draft.query_start(*args), 0)
        for changes in (dict(prefill_len_np=[8192]), dict(num_tokens_after_padding=8192),
                        dict(num_draft_tokens=1), dict(is_dummy=True), dict(num_reqs=2)):
            with patch.multiple(b, create=True, **changes), draft.tail_scope(spec):
                self.assertEqual(draft.query_start(*args), 0)

    def test_shortlist_reranks_only_draft_candidates(self):
        scores = torch.arange(64, dtype=torch.float16)[None, :]
        rows = -scores.T.contiguous()
        with patch.object(draft, "project", return_value=scores):
            result = draft.shortlist(torch.ones(1, 1, dtype=torch.float16), None, None, rows)
        self.assertEqual(result.argmax().item(), 32)
        self.assertTrue(result[0, :32].isneginf().all())
        torch.testing.assert_close(result[0, 32:], rows[32:, 0])

    def test_group_table(self):
        ids = torch.arange(512, dtype=torch.int32).expand(32, 512)
        tail = torch.arange(32, dtype=torch.int32) + 512
        groups = prefill.group_table(ids, tail)
        self.assertTrue(groups.is_contiguous())
        self.assertEqual(groups.shape, (32, 520))
        torch.testing.assert_close(groups[:, :512], ids)
        torch.testing.assert_close(groups[:, 512], tail)
        self.assertEqual(groups[:, 513:].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            prefill.group_table(ids.long(), tail)

    def test_pruned_group_top(self):
        # Distinct scores avoid assuming any hardware-specific ordering of ties.
        n = 20480
        scores = torch.randperm(n, generator=torch.Generator().manual_seed(31)).float()
        scores = torch.stack([scores.roll(i * 7) for i in range(32)])
        offsets = torch.arange(32, dtype=torch.int32)[:, None]
        chosen = impl.group_top(scores, offsets, torch.arange(16, dtype=torch.int32))
        expected = scores.topk(512, dim=1).indices
        torch.testing.assert_close(chosen.long().sort().values, expected.sort().values)

    def test_contiguous_page_boundary(self):
        from qwen4_exp.contiguous_kv import slots

        actual, valid = slots(torch.tensor([287]), 288, torch.tensor(1152), torch.arange(4))
        self.assertEqual(actual.tolist(), [2300, 2301, 2302, 2303, 2304, 2304, 2304])
        self.assertEqual(valid.tolist(), [True] * 5 + [False, False])

    def test_replay_reuses_group_metadata(self):
        from qwen4_exp.replay_index import ReplayIndex, replay_groups

        builder = type("QSAIndexerMetadataBuilder", (), {})()
        group = NS(layer_names=["raw", "compressed"], get_metadata_builder=lambda _: builder)
        indexer = NS(raw_key_cache=NS(prefix="raw"), compressed_key_cache=NS(prefix="compressed"))
        state = NS(_graph_qsa_layers=[NS(indexer=indexer)])
        groups = [[group]]
        wrapped = replay_groups(state, groups)
        self.assertIsInstance(wrapped[0][0], ReplayIndex)
        self.assertIs(wrapped, replay_groups(state, groups))

    def test_real_budget(self):
        # Ascending group scores, shuffled physical pages, exclude future groups.
        table = torch.arange(32, -1, -1)
        cache = torch.zeros(33, 16, 1, 128)
        cache[table, :, 0, 0] = torch.arange(528.).reshape(33, 16)
        for start, end in [(2046, 2050), (2048, 2056), (2055, 2063), (2060, 2061)]:
            pos = torch.arange(start, end)
            q = torch.ones(len(pos), 4, 128)
            ids, valid = impl._selected_tokens(q, cache, table, pos, 4, 2048, last_pos=end-1)
            for i, n in enumerate(range(start + 1, end + 1)):
                first = max(0, n // 4 * 4 - 2048)
                self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(first, n)))

    def test_128k_last_tile(self):
        # Only the final eight queries, with the full 32768-group index.
        table = torch.arange(255, -1, -1)
        cache = torch.zeros(256, 128, 1, 128)
        cache[table, :, 0, 0] = torch.arange(32768.).reshape(256, 128)
        p = torch.arange(131064, 131072)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 128), cache, table, p, 4, 2048, last_pos=131071)
        for i, n in enumerate(range(131065, 131073)):
            self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(n//4*4 - 2048, n)))

    def test_tied_scores(self):
        p = torch.arange(12, 20)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 8), torch.zeros(2, 4, 1, 8),
                                           torch.tensor([1, 0]), p, 4, 8, last_pos=19)
        for i, n in enumerate(range(13, 21)):
            selected = ids[i, valid[i]].tolist()
            self.assertEqual(len(set(selected)), 8 + n % 4)
            self.assertTrue(all(0 <= x < n for x in selected))
            self.assertTrue(set(range(n - n % 4, n)).issubset(selected))

    def test_paged_chunk_equivalence(self):
        self._paged_chunk_equivalence(impl, 2)

    def test_multi_chip_reference(self):
        from qwen4_exp import qsa_fallback
        for tp in (2, 4, 8, 16):
            with self.subTest(tp=tp):
                self._paged_chunk_equivalence(qsa_fallback, 16 // tp)

    def test_generic_paged_prefill(self):
        from qwen4_exp import qsa_generic
        for tp in (2, 4, 8, 16):
            with self.subTest(tp=tp):
                self._paged_chunk_equivalence(qsa_generic, 16 // tp)

    def test_generic_prefill_real_pages(self):
        """The optimized loop must run on both KV layouts, including a partial tail."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(28)
        dim = 16
        pos = torch.arange(2286, 2321)
        n = len(pos)
        pages = torch.tensor([2, 0, 1])
        group_table = torch.tensor([[1, 2, 0]])
        raw = NS(num_actual_tokens=n, logical_positions=pos, query_start_loc=torch.tensor([0, n]),
                 block_table=torch.tensor([[0]]), slot_mapping=pos % 4)
        main = NS(block_table=pages[None, :], slot_mapping=pages[pos // 1152] * 1152 + pos % 1152)
        ring = torch.randn(1, 4, 1, dim).half()
        groups = torch.randn(3, 288, 1, dim).half()
        hidden, key, value = torch.randn(3, n, 1, dim).half()
        iq = torch.randn(n, 4, dim).half()
        q = torch.randn(n, 8, dim).half()
        for axis in (0, 1):
            initial = torch.randn(2, 3, 1152, 1, dim).half().transpose(0, axis).contiguous()

            def run(module):
                cache = initial.clone()
                idx = NS(compress_ratio=4, index_head_dim=dim,
                         raw_key_cache=NS(key_cache=ring.clone(), rope_position_cache=None),
                         compressed_key_cache=NS(kv_cache=groups.clone()), project_qk=lambda h, p: (iq, h),
                         normalize_compressed_keys=lambda x, p: x)
                out = torch.empty_like(q)
                module.sparse_paged_qsa(idx, hidden, pos, q, key, value, cache.unbind(axis), out,
                                        main, raw, NS(block_table=group_table), dim**-0.5, 2048)
                return out, cache, idx.compressed_key_cache.kv_cache, idx.raw_key_cache.key_cache

            expected = run(qsa_fallback)
            with patch.object(qsa_fallback, "_selected_tokens", side_effect=AssertionError("unexpected fallback")):
                actual = run(qsa_generic)
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_generic_selection_matches_reference(self):
        """Changing the matmul tile must not reorder equal scores at the TopK cutoff."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(28)
        for last, rows in ((2079, 32), (4096, 31), (262143, 9), (262144, 1)):
            group_count = (last + 1) // 4
            page = 288
            pages = (group_count + page - 1) // page
            table = torch.randperm(pages)
            groups = torch.randn(pages, page, 1, 8).half()
            keys = groups.index_select(0, table)[:, :, 0].flatten(0, 1)
            pos = torch.arange(last + 1 - rows, last + 1)
            for ties in (False, True):
                q = torch.randn(rows, 4, 8).half()
                if ties:
                    q.zero_()
                with self.subTest(last=last, ties=ties):
                    actual = qsa_generic._select(q, keys, pos, pos.tolist(), torch.arange(group_count),
                                                 torch.arange(4), 2048)
                    ref = [qsa_fallback._selected_tokens(q[i:i+8], groups, table, pos[i:i+8], 4, 2048,
                                                        last_pos=int(pos[i:i+8][-1]))
                           for i in range(0, rows, 8)]
                    for got, want in zip(actual, zip(*ref)):
                        self.assertTrue(torch.equal(got, torch.cat(want)))

    def test_generic_pipe_pages_and_bounds(self):
        from qwen4_exp import flat_kv, qsa_generic as g

        for page in (384, 640, 1152):
            length = 4096
            count = (length + page - 1) // page
            table = torch.randperm(count) + 1
            # Interleaved K and V. Poison every byte of the unused null page.
            cache = torch.randn(count + 1, 2, page, 1, 256).half()
            cache[0].fill_(float("nan"))
            (k, pitch), (v, _) = map(flat_kv.flat, cache.unbind(1))
            slots = (table[:, None] * pitch + torch.arange(page)).flatten()
            with patch.object(prefill, "pack_pages", side_effect=lambda x, n: x[:n]):
                live = g._pack_live_kv(k, v, slots, length)
            for index, tensor in enumerate(live):
                expected = cache[table, index].flatten(0, 1)[:length]
                self.assertTrue(torch.equal(tensor, expected))
            for heads in (1, 2, 4, 8):
                q = torch.empty(128, heads, 256, dtype=torch.float16)
                self.assertTrue(g._pipe_layout(q, q, k, v, len(q), length, 2048))
                for rows, total, budget in ((127, 4096, 2048), (129, 4096, 2048), (128, 4097, 2048),
                                            (128, 2048, 2048), (128, 65568, 2048), (128, 4096, 1024)):
                    self.assertFalse(g._pipe_layout(q, q, k, v, rows, total, budget))
                self.assertFalse(g._pipe_layout(q, q, k.float(), v, len(q), length, 2048))

    def test_tp2_sparse_tail_matches_dense_selection(self):
        # 只给 Q、K 的第一维赋值，让稀疏内核替身按索引乘标量，与旧路径的真实稠密乘法对照。
        n, history = 128, 16384
        positions = torch.arange(history, history+n)
        pages = (history+n+1151)//1152 + 1
        raw = NS(num_actual_tokens=n, logical_positions=positions, query_start_loc=torch.tensor([0, n]))
        main = NS(slot_mapping=1152+positions)
        cache = [torch.zeros(pages, 1152, 1, 256, dtype=torch.float16) for _ in range(2)]
        flat = cache[0][1:].view(-1, 1, 256)
        flat[:, 0, 0] = (torch.arange(len(flat)) % 97 - 48).half() / 16
        keys = flat[positions]
        query = torch.zeros(n, 8, 256, dtype=torch.float16)
        query[..., 0] = torch.arange(1, 9).half()
        rng = torch.Generator().manual_seed(310)
        grouped = torch.randn(pages, 288, 1, 128, generator=rng).half()
        iq = torch.randn(n, 1, 128, generator=rng).half()
        indexer = NS(compress_ratio=4, compressed_key_cache=NS(kv_cache=grouped))
        calls = []

        def sparse(q, k, groups):
            slots = (groups[:, :516, None]*4 + torch.arange(4)).flatten(1)
            return q.view(32, 8, 256)[:, :, :1] * k[slots, 0, 0][:, None]

        def pv(mode, probs, values, groups, out):
            calls.append((mode, groups, probs))

        with patch.object(impl, "_update_indexer", return_value=(iq, grouped)), \
                patch.object(draft, "query_start", return_value=n-32), \
                patch.object(prefill, "pack_pages", side_effect=lambda x, length: x[:length]), \
                patch.object(prefill, "sparse_qk", side_effect=sparse) as qk, patch.object(prefill, "apply_pv", pv):
            for profile in ("p96-base", "p96"):
                with patch.dict(os.environ, QWEN4_PREFILL=profile), prefill.target_scope():
                    impl.sparse_paged_qsa(indexer, iq, positions, query, keys, keys, cache,
                                          torch.empty_like(query), main, raw, None, 0.0625, 2048)
        qk.assert_called_once()
        (old_mode, old_ids, old), (mode, ids, probs) = calls
        self.assertEqual((old_mode, mode), ("pv49", "pipe53"))
        self.assertTrue(torch.equal(old_ids, ids))
        self.assertTrue(torch.equal(old, probs[..., :2051]))
        self.assertEqual(tuple(probs.shape), (32, 8, 2064))
        self.assertFalse(probs[..., 2051:].any())

    def test_generic_pipe_causal_groups(self):
        from qwen4_exp import qsa_generic as g

        pos = torch.arange(4064, 4096)
        visible = (pos + 1) // 4
        best = visible[:, None] - torch.arange(1, 513)
        ids, valid = g._expand(best, visible, pos, torch.arange(4))
        packed = (torch.empty(1024), torch.empty(1024))

        def scores(q, keys, groups):
            self.assertIs(keys, packed[0])
            self.assertEqual(tuple(q.shape), (256, 256))
            self.assertTrue(torch.equal(q.view(32, 8, 256)[:, :heads], query * 0.0625))
            self.assertFalse(q.view(32, 8, 256)[:, heads:].any())
            self.assertTrue(torch.equal(groups[:, :512], best.int()))
            self.assertTrue(torch.equal(groups[:, 512], (pos // 4).int()))
            self.assertTrue(((groups >= 0) & (groups < len(keys))).all())
            return torch.zeros(32, 8, 2064, dtype=q.dtype)

        def pv(mode, probs, values, groups, out):
            self.assertIs(values, packed[1])
            self.assertEqual(mode, "pipe53")
            self.assertEqual(tuple(probs.shape), (32, 8, 2064))
            self.assertTrue(torch.equal(probs[:, :, :2051] > 0, valid[:, None, :].expand(-1, 8, -1)))
            self.assertFalse(probs[:, :, 2051:].any())
            out.copy_(torch.arange(8).view(1, 8, 1))

        for heads in (1, 2, 4, 8):
            query = torch.randn(32, heads, 256).half()
            output = torch.empty_like(query)
            with patch.object(prefill, "sparse_qk", scores), patch.object(prefill, "apply_pv", pv):
                g._pipe_rows(query, output, packed, pos, ids, valid, 0.0625)
            self.assertTrue(torch.equal(output, torch.arange(heads).view(1, heads, 1).expand_as(output)))

    def test_generic_tp_selection(self):
        """Simulate each rank with non-aligned request tails and both scoring tile sizes."""
        from qwen4_exp import qsa_generic as g
        import torch.distributed as dist

        group = object()
        for world in (2, 4, 8, 16):
            self.assertEqual(g._shared_prefix(255, world), 0)
            self.assertEqual(g._shared_prefix(543, world), 512)
            for limit in (768, 16384):
                with self.subTest(world=world, limit=limit):
                    pos = torch.arange(3584, 4127)
                    visible = (pos + 1) // 4
                    cols = torch.arange(1031)
                    keys = cols.float().view(-1, 1)
                    q = torch.ones(len(pos), 4, 1)
                    # Distinct increasing positive scores have known Top512 sets.
                    want = visible[:512, None] - torch.arange(512, 0, -1)
                    exchanged = []

                    def gather(out, local, *, group):
                        self.assertEqual(local.dtype, torch.int32)
                        self.assertEqual(local.shape, (512 // world, 512))
                        exchanged.append(local)
                        out.copy_(want)

                    with patch.object(g, "_MAX_BATCH_COLS", limit), \
                            patch.object(dist, "get_world_size", return_value=world), \
                            patch.object(dist, "all_gather_into_tensor", gather):
                        for rank in range(world):
                            with patch.object(dist, "get_rank", return_value=rank):
                                shared = g._share(q, keys, visible, pos.tolist(), cols, group)
                                self.assertTrue(torch.equal(shared, want))
                    self.assertTrue(torch.equal(torch.cat(exchanged).sort(dim=1).values, want))

    def test_generic_tp_local_fallback(self):
        from qwen4_exp import qsa_generic as g
        pos = torch.arange(2048, 2313)
        cols = torch.arange(578)
        q = torch.ones(len(pos), 4, 1)
        keys = torch.zeros(len(cols), 1)
        lanes = torch.arange(4)
        with patch.object(g, "_SHARE", False), patch.object(g, "_share", side_effect=AssertionError):
            tiles = list(g._tiles(q, keys, pos, pos.tolist(), cols, lanes, 2048, 0, len(pos)))
        self.assertTrue(torch.equal(torch.cat([t[2] for t in tiles]), pos))
        for a, b, rows, ids, valid in tiles:
            expected = g._select(q[a:b], keys, rows, rows.tolist(), cols, lanes, 2048)
            self.assertTrue(torch.equal(ids, expected[0]))
            self.assertTrue(torch.equal(valid, expected[1]))

    def test_generic_fallback(self):
        from qwen4_exp import qsa_generic
        pos = torch.arange(8, 40)
        cache = torch.empty(2, 5, 8, 1, 16)[..., ::2].unbind()
        for end, logical in ((7, pos.tolist()), (32, pos.flip(0).tolist()), (32, pos.tolist())):
            self.assertFalse(qsa_generic._prefill(None, None, cache, None, None, None, None,
                                                 pos, logical, 0, end, 4, 8, 1.0))

    def test_generic_graph_rejection(self):
        from qwen4_exp import qsa_fallback
        for tp in (2, 4, 8, 16):
            for batch in (False, True):
                with self.subTest(tp=tp, batch=batch), patch.object(qsa_fallback, "_BATCH_VERIFY", batch):
                    self._paged_chunk_equivalence(qsa_fallback, 16 // tp, replay=True)

    def test_stable_short_softmax(self):
        from qwen4_exp import qsa

        # Scoring sees real columns only. Check that extra KV rows cannot
        # participate in the dense softmax or change the returned shape.
        torch.manual_seed(67)
        for width, replay in ((1, 2048), (57, 2051), (2048, 2051), (2051, 2051), (57, 0)):
            with self.subTest(width=width, replay=replay):
                x = torch.randn(2, 3, 2, width)
                if width > 1:
                    x[..., -1] = -torch.inf
                padded = x.new_full((*x.shape[:-1], max(width, replay)), -torch.inf)
                padded[..., :width] = x
                expected = padded.softmax(-1)[..., :width]
                actual = qsa._attention_softmax(x, replay)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[..., 0]))

    def test_short_verify_matches_graph_with_partial_groups(self):
        from qwen4_exp import qsa

        # Two paged requests could have disjoint, permuted physical slots.
        # A masked tail never has to address the next physical page.
        table = torch.arange(32).flip(0)
        k, v = (torch.randn(32, 64, 1, 16).half() for _ in range(2))
        for start in (1, 51, 62, 2040):
            pos = torch.arange(start, start + 8)
            slots = table[pos // 64] * 64 + pos % 64
            q = torch.randn(8, 4, 16).half()
            expected, actual = torch.empty_like(q), torch.empty_like(q)
            complete = torch.arange(2048).expand(8, -1)
            boundary = ((pos[:, None] + 1) // 4) * 4
            tail = boundary + torch.arange(3)
            selected = torch.minimum(torch.cat((complete, tail), 1), pos[:, None])
            visible = torch.cat((complete < boundary, tail <= pos[:, None]), 1)
            indices = table[selected // 64] * 64 + selected % 64
            keys, values = (x.flatten(0, 1).index_select(0, slots) for x in (k, v))
            qsa.graph_paged_qsa(q, keys, values, (k, v), expected, (slots, indices, visible), 0.25)
            with patch.object(qsa, "REPLAY_BATCH", True):
                qsa._dense_request(q, actual, k, v, table, 64, pos.tolist(), 0, len(q), 0.25,
                                   replay_width=2051, device_positions=pos)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_stable_qsa_order(self):
        from qwen4_exp import qsa_fallback as qsa

        for first in (0, 54, 2045, 2048, 2050, 2052, 8179):
            pos = torch.arange(first, first + 8)[:, None]
            visible = (pos + 1) // 4
            cols = torch.arange(512)
            best = torch.where(visible <= 512, cols, cols.flip(0))
            full = (best[..., None] * 4 + torch.arange(4)).flatten(1)
            tail = visible * 4 + torch.arange(3)
            selected = torch.cat((full, tail), 1)
            mask = torch.cat(((best < visible).repeat_interleave(4, 1), tail <= pos), 1)
            with patch.object(qsa, "STABLE_BATCH", False):
                self.assertIs(qsa._ordered_mask(mask, pos, visible, 512), mask)
            with patch.object(qsa, "STABLE_BATCH", True):
                updated = qsa._ordered_mask(mask, pos, visible, 512)
                for row, p in enumerate(pos.flatten().tolist()):
                    single = qsa._ordered_mask(mask[row], pos[row], visible[row], 512)
                    torch.testing.assert_close(single, updated[row])
                    before = selected[row, mask[row]]
                    after = selected[row, single]
                    torch.testing.assert_close(before, after)
                    if (p + 1) // 4 <= 512:
                        torch.testing.assert_close(after, torch.arange(p + 1))
                        torch.testing.assert_close(single, torch.arange(2051) <= p)
                    else:
                        torch.testing.assert_close(single, mask[row])

    def test_mtp_batch_matches_serial(self):
        from qwen4_exp import qsa_fallback as qsa

        torch.manual_seed(410)
        dim = 8
        for start in (0, 2045, 2046, 2047, 2048, 2051, 2054):
            # Include the rounded-up 16-row ring on 640/256-token pages
            # when a 12-row ring would not divide the manager page.
            for width, ring in ((w, r) for w in range(2, 9) for r in (w + 3, ((w + 6) // 4) * 4, 16)):
                pos = torch.arange(start, start + width)
                rows = torch.arange(2064).reshape(-1, 8).flip(0).flatten()
                groups = torch.arange(516).reshape(-1, 4).flip(0).flatten()
                # Incomplete groups must not claim the next page.
                groups = groups[torch.arange(516).clamp_max(max(0, (start + width) // 4 - 1))]
                inputs = (pos, torch.tensor([1]), rows[pos], rows, groups)
                x = torch.randn(width, 1, dim)
                iq = torch.randn(width, 4, dim)
                q = torch.randn(width, 2, dim)
                k, v = torch.randn(2, width, 1, dim)
                pages = torch.randn(2, 258, 8, 1, dim)
                raw = torch.randn(2, 1, ring, dim)
                rope = torch.randint(0, 64, (2, 1, ring, 3))
                compressed = torch.randn(129, 4, 1, dim)
                if ring == width + 3:
                    # Force tied scores and exercise one-dimensional positions.
                    iq.zero_()
                    coords = pos
                else:
                    coords = torch.stack((pos, pos + 2, pos + 3))

                def replay(batch):
                    index = NS(key_cache=raw.clone(), rope_position_cache=rope.clone())
                    keys = NS(kv_cache=compressed.clone())
                    idx = NS(compress_ratio=4, raw_key_cache=index, compressed_key_cache=keys,
                             project_qk=lambda h, p: (iq, h),
                             normalize_compressed_keys=lambda h, a: h + a.float().sum().remainder(7))
                    cache = pages.clone()
                    out = torch.empty_like(q)
                    with patch.object(qsa, "_BATCH_VERIFY", batch), \
                            patch.object(qsa, "_graph_verify", wraps=qsa._graph_verify) as verify:
                        qsa.graph_sparse_paged_qsa(idx, x, coords, q, k, v, cache.unbind(),
                                                   out, inputs, dim**-0.5, 2048)
                    self.assertEqual(verify.call_count, (width + 3) // 4 if batch else 0)
                    return out, cache, index.key_cache, index.rope_position_cache, keys.kv_cache

                with self.subTest(start=start, width=width, ring=ring):
                    for a, b in zip(replay(False), replay(True), strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_mtp_requires_rollback_space(self):
        from qwen4_exp import qsa_fallback
        for width, ring in ((w, w + 2) for w in range(2, 9)):
            pos = torch.arange(width)
            q = torch.ones(width, 1, 8)
            raw = NS(key_cache=torch.zeros(1, ring, 1, 8))
            idx = NS(compress_ratio=4, raw_key_cache=raw)
            inputs = (pos, torch.tensor([0]), pos, pos, pos)
            with self.subTest(width=width, ring=ring), self.assertRaisesRegex(ValueError, "raw slots"):
                qsa_fallback.graph_sparse_paged_qsa(
                    idx, q, pos, q, q, q, (q, q), q.clone(), inputs, 1.0, 8)

    def test_generic_dispatch(self):
        name = "_install_pc_eager_cudagraph_dispatch"
        env = helpers("worker/v2/model_runner.py", name)
        env.update(OPTIMIZED=False, BatchExecutionDescriptor=NS, CUDAGraphMode=NS(NONE="eager"))
        manager = NS(dispatch=lambda *a, **kw: NS(cg_mode="graph"))
        runner = NS(cudagraph_manager=manager, _force_eager_pc_batch=False, _force_eager_spec_batch=False)
        env[name](runner)
        # Identical token counts, different request boundaries.
        self.assertEqual(manager.dispatch(1, 2, 2, 0).cg_mode, "graph")
        self.assertEqual(manager.dispatch(2, 2, 1, 0).cg_mode, "eager")
        self.assertEqual(manager.dispatch(4, 8, 2, 0).cg_mode, "eager")
        runner._force_eager_spec_batch = True
        self.assertEqual(manager.dispatch(1, 2, 2, 0).cg_mode, "eager")

    def test_packed_ple_history(self):
        ids = helpers("models/qwen4_exp/ple.py", "ple_ngram_ids")["ple_ngram_ids"]
        history = torch.tensor([[7, 8], [9, 0], [11, 12]])
        tokens = torch.tensor([1, 2, 3, 4, 0, 6])
        starts = torch.tensor([0, 2, 3, 6])
        params = (torch.tensor([1, 3, 5]), torch.tensor([71, 83]), torch.tensor([0, 71]), 0, 1)
        actual = ids(tokens, starts, history, *params)
        expected = [ids(tokens[a:b], torch.tensor([0, b-a]), history[i:i+1], *params)
                    for i, (a, b) in enumerate(zip(starts[:-1], starts[1:]))]
        torch.testing.assert_close(actual, torch.cat(expected))

    def test_packed_qsa_isolation(self):
        """Compare independent requests with a mixed batch whose order changes."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(310)
        n, dim = 321, 8
        q = torch.randn(2, n, 2, dim)
        k, v, h = torch.rand(3, 2, n, 1, dim)
        # Pages of the two sequences are interleaved in physical memory.
        pages = torch.arange(82).reshape(41, 2).T
        compressed = torch.arange(42).reshape(21, 2).T.flip(1)

        def execute(qsa, schedule, *, planned=False):
            cache = torch.zeros(2, 82, 8, 1, dim).unbind()
            raw = NS(key_cache=torch.zeros(2, 4, 1, dim), rope_position_cache=None)
            groups = NS(kv_cache=torch.zeros(42, 4, 1, dim))
            idx = NS(compress_ratio=4, index_head_dim=dim, raw_key_cache=raw, compressed_key_cache=groups,
                     project_qk=lambda x, p: (x, x), normalize_compressed_keys=lambda x, p: x)
            results = torch.empty_like(q)
            for parts in schedule:
                order = [i for i, _, _ in parts]
                starts = [0]
                for _, a, b in parts:
                    starts.append(starts[-1] + b - a)
                p = torch.cat([torch.arange(a, b) for _, a, b in parts])
                who = torch.cat([torch.full((b-a,), i) for i, a, b in parts])
                main = NS(block_table=pages[order], slot_mapping=pages[who, p//8]*8+p%8)
                side = NS(num_actual_tokens=len(p), logical_positions=p, query_start_loc=torch.tensor(starts),
                          block_table=torch.tensor(order)[:, None], slot_mapping=who*4+p%4)
                if planned:
                    batch = NS(num_reqs=len(parts), num_reqs_after_padding=len(parts), pcp=None,
                               num_tokens=len(p), num_tokens_after_padding=len(p), query_start_loc_np=starts,
                               num_computed_tokens_np=[a for _, a, _ in parts],
                               num_scheduled_tokens=[b-a for _, a, b in parts],
                               seq_lens_np=[b for _, _, b in parts])
                    raw.prefix = "target.indexer.raw"
                    layer = NS(layer_name="target", indexer=idx)
                    qsa_fallback.bind_target_step(batch, {"target": main}, [layer])
                    self.assertIsNotNone(main.qsa_310_step)
                y = torch.empty_like(q[who, p])
                qsa.sparse_paged_qsa(idx, h[who,p], p, q[who,p], k[who,p], v[who,p], cache, y,
                                     main, side, NS(block_table=compressed[order]), dim**-0.5, 8)
                results[who,p] = y
            return results, *cache, raw.key_cache, groups.kv_cache

        isolated = execute(qsa_fallback, [[(0, 0, n)], [(1, 0, n)]])
        for qsa in (qsa_fallback, qsa_generic):
            for split in (3, 137):
                with self.subTest(implementation=qsa.__name__, split=split):
                    schedule = [[(0, 0, 319), (1, 0, split)], [(1, split, n), (0, 319, n)]]
                    mixed = execute(qsa, schedule)
                    with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host read")), \
                            patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected scalar read")), \
                            patch.object(torch.Tensor, "tolist", side_effect=AssertionError("unexpected list read")):
                        planned = execute(qsa, schedule, planned=True)
                    for ref, actual in zip(mixed, planned, strict=True):
                        self.assertTrue(torch.equal(actual, ref))
                    for expected, actual in zip(isolated, mixed):
                        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_generic_long_last_group(self):
        """Exercise the 256K boundary and a partial final group on CPU."""
        from qwen4_exp import qsa_fallback as qsa
        for length in (9217, 262144, 262145):
            with self.subTest(length=length):
                count = (length + 3) // 4
                slots = torch.empty(count, dtype=torch.long)
                # Deliberately no extra page for an incomplete group.
                table = torch.arange((length // 4 + 127) // 128)
                qsa.refresh_rows(slots, torch.arange(count), table, 128, torch.tensor([length // 4 - 1]))
                self.assertEqual(slots[-1].item(), length // 4 - 1)
                groups = torch.arange(table.numel()*128).float().view(-1, 128, 1, 1)
                selected, valid = qsa._selected_tokens(torch.ones(1, 1, 1), groups, table,
                                                       torch.tensor([length-1]), 4, 2048, last_pos=length-1)
                self.assertEqual(sorted(selected[valid].tolist()), list(range(length//4*4-2048, length)))
                # Exercise the replay implementation at the true logical length.
                # Use one-dimensional heads and identity positions to limit CPU RAM.
                rows = torch.arange(length)
                groups = NS(kv_cache=groups)
                raw = NS(key_cache=torch.zeros(1, 4, 1, 1), rope_position_cache=None)
                idx = NS(compress_ratio=4, raw_key_cache=raw, compressed_key_cache=groups,
                         project_qk=lambda h, p: (h, h), normalize_compressed_keys=lambda x, p: x)
                pos = rows[-1:]
                inputs = (pos, torch.tensor([0]), pos, rows, slots)
                cache = (torch.zeros(1, length, 1, 1), torch.ones(1, length, 1, 1))
                q = torch.ones(1, 1, 1)
                out = torch.empty_like(q)
                qsa.graph_sparse_paged_qsa(idx, q, pos, q, q, q, cache, out, inputs, 1.0, 2048)
                torch.testing.assert_close(out, q)

    def _paged_chunk_equivalence(self, implementation, heads, replay=False):
        torch.manual_seed(17)
        n, dim, budget = 39, 8, 8
        q = torch.randn(n, heads, dim)
        k, v = torch.randn(2, n, 1, dim)
        # Positive scores with distinct group ranking. Pooling and page writes are real.
        hidden = torch.rand(n, 1, dim)
        iq = torch.rand(n, 4, dim)
        expected = []
        for end in range(1, n + 1):
            full = end // 4 * 4
            pooled = hidden[:full].reshape(full // 4, 4, dim).mean(1)
            scores = (iq[end-1] @ pooled.T).relu().sum(0)
            groups = scores.argsort(descending=True)[:budget // 4].tolist()
            indices = [4*g+j for g in groups for j in range(4)] + list(range(full, end))
            weights = (q[end-1] @ k[indices, 0].T * dim**-0.5).softmax(-1)
            expected.append(weights @ v[indices, 0])
        table = torch.tensor([[3, 1, 4, 0, 2]])
        if replay:
            # Poison rejected rows, then overwrite them across ring and page boundaries.
            for width, keep in ((w, k) for w in range(1, 9) for k in range(1, w + 1)):
                cache = torch.zeros(2, 5, 8, 1, dim).unbind(0)
                # Use the minimum safe capacity so rejection of a second
                # four-token tile also exercises the raw ring wraparound.
                ring = width + 3
                raw = NS(key_cache=torch.zeros(1, ring, 1, dim), rope_position_cache=None)
                groups = NS(kv_cache=torch.zeros(3, 4, 1, dim))
                idx = NS(compress_ratio=4, raw_key_cache=raw, compressed_key_cache=groups,
                         project_qk=lambda h, p: (iq[p], h), normalize_compressed_keys=lambda x, p: x)
                rows = torch.empty(40, dtype=torch.long)
                compressed = torch.empty(10, dtype=torch.long)
                start = 0
                while start < n:
                    stop = min(start + width, n)
                    positions = torch.arange(start, stop)
                    last = positions[-1:]
                    implementation.refresh_rows(rows, torch.arange(40), table[0], 8, last)
                    implementation.refresh_rows(compressed, torch.arange(10), torch.tensor([2, 0, 1]), 4, last // 4)
                    inputs = (positions, torch.tensor([0]), rows[positions], rows, compressed)
                    h, keys, values = (x[start:stop].clone() for x in (hidden, k, v))
                    accepted = min(keep, stop - start)
                    h[accepted:], keys[accepted:], values[accepted:] = 9, 11, 13
                    out = torch.empty_like(q[start:stop])
                    implementation.graph_sparse_paged_qsa(
                        idx, h, positions, q[start:stop], keys, values, cache, out, inputs, dim**-0.5, budget)
                    torch.testing.assert_close(out[:accepted], torch.stack(expected[start:start + accepted]),
                                               atol=1e-6, rtol=1e-5)
                    start += accepted
            return
        for ends in ([n], [3, 7, 9, 14, 23, 32, n], range(1, n+1)):
            with self.subTest(ends=ends):
                cache = torch.zeros(5, 2, 8, 1, dim).unbind(1)
                raw_cache = NS(key_cache=torch.zeros(1, 4, 1, dim), rope_position_cache=None)
                group_cache = NS(kv_cache=torch.zeros(3, 4, 1, dim))
                idx = NS(compress_ratio=4, index_head_dim=dim, raw_key_cache=raw_cache,
                         compressed_key_cache=group_cache, project_qk=lambda h, p: (iq[p], h),
                         normalize_compressed_keys=lambda x, p: x)
                out = torch.empty_like(q)
                start = 0
                for stop in ends:
                    s = slice(start, stop)
                    p = torch.arange(start, stop)
                    raw = NS(logical_positions=p, num_actual_tokens=len(p),
                             query_start_loc=torch.tensor([0, len(p)]),
                             block_table=torch.tensor([[0]]), slot_mapping=p % 4)
                    main = NS(block_table=table, slot_mapping=table[0, p//8]*8+p%8)
                    comp = NS(block_table=torch.tensor([[2, 0, 1]]))
                    implementation.sparse_paged_qsa(
                        idx, hidden[s], p, q[s], k[s], v[s], cache,
                        out[s], main, raw, comp, dim**-0.5, budget,
                    )
                    start = stop
                torch.testing.assert_close(out, torch.stack(expected), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    print("CPU torch", torch.__version__, flush=True)
    unittest.main(verbosity=2)
