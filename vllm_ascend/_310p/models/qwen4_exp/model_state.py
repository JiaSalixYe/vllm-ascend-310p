# Modified for Qwen4 TP2 on Ascend 310P (community fork).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import os

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.models.qwen4_exp.execution import DEVICE_QSA_METADATA, MAX_VERIFY_WIDTH, OPTIMIZED, STABLE_BATCH
from vllm_ascend._310p.models.qwen4_exp.execution import TP2_LENGTH_BLOCKS
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


def _uses_310p_gdn(layer):
    # patch_idex_310 installs the 310P forward on vLLM's Qwen class in
    # place. Its instances do not inherit AscendGatedDeltaNetAttention310.
    return isinstance(layer, AscendGatedDeltaNetAttention310) or (
        not OPTIMIZED and getattr(type(layer), "_forward_core", None) is AscendGatedDeltaNetAttention310._forward_core
    )


class AscendQwen4Exp310ModelState(AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._decode_graph = not vllm_config.model_config.enforce_eager
        if not self._decode_graph:
            return
        budget = vllm_config.model_config.hf_text_config.indexer_budget
        self._graph_arange = torch.arange(budget, device=device, dtype=torch.int64)
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self._graph_query_len = vllm_config.num_speculative_tokens + 1
        capacity = max_requests * self._graph_query_len
        self._graph_qsa = (
            torch.zeros(capacity, device=device, dtype=torch.int64),
            torch.zeros((capacity, budget), device=device, dtype=torch.int64),
            torch.ones((capacity, budget), device=device, dtype=torch.bool),
        )
        max_len = vllm_config.model_config.max_model_len
        self._tp2_limit = max_len - 1
        self._short_graph_enabled = (
            os.getenv("VLLM_310P_HYBRID") == "1" and os.getenv("VLLM_310P_SHORT_GRAPH") == "1"
        )
        self._capture_short_qsa = False
        self._replay_short_qsa = False
        self._capture_qsa_limit = self._replay_qsa_limit = 0
        self._qsa_buckets = ()
        self._short_lookup = None
        self._logged_history_reuse = False
        self._graph_long_qsa = None
        if max_len > budget and not OPTIMIZED:
            if not 1 <= self._graph_query_len <= MAX_VERIFY_WIDTH or budget != 2048:
                raise ValueError("Generic QSA graph expects K=0..7 and a 2048-token indexer budget")
            # Only single-request decode is replayed, even when the scheduler
            # admits more sequences. Include the final incomplete group.
            width = self._graph_query_len
            self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
            self._graph_group_columns = torch.arange((max_len + 3) // 4, device=device, dtype=torch.long)
            self._graph_row_layouts = {} if DEVICE_QSA_METADATA else None
            self._graph_long_qsa = (
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros_like(self._graph_main_columns),
                torch.zeros_like(self._graph_group_columns),
            )
            self._generic_replayed = False
        elif max_len > budget:
            if max_requests != 1 or capacity not in (1, 2) or max_len not in TP2_LENGTH_BLOCKS or budget != 2048:
                raise ValueError("TP2 长图只支持单请求、一或两行、256K 或 384K")
            # Fixed addresses throughout replay. Both rows share the
            # position lookup across all ten sparse layers.
            offsets = torch.arange(self._tp2_limit, dtype=torch.long, device="cpu")
            self._group_lookup = torch.stack((offsets // 4, (offsets + 1) // 4), dim=1).to(device)
            groups = self._tp2_limit // 4
            self._p23_offsets = torch.arange(4, device=device, dtype=torch.long)
            self._graph_long_qsa = (
                torch.zeros(capacity, device=device, dtype=torch.long),
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(capacity, device=device, dtype=torch.long),
                torch.zeros(max_len, device=device, dtype=torch.long),
                torch.arange(max_len // 4, device=device, dtype=torch.long)+288,
                torch.zeros((capacity, 2), device=device, dtype=torch.long),
                torch.zeros((capacity, groups + 1, 4), device=device, dtype=torch.long),
                torch.zeros((capacity, groups + 1, 4), device=device, dtype=torch.bool),
                torch.full((1,), groups, device=device, dtype=torch.long),
            )
            self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
            self._graph_group_columns = torch.arange(max_len // 4, device=device, dtype=torch.long)
            if self._short_graph_enabled:
                from .hybrid_graph import read_buckets, short_tables

                self._qsa_buckets = read_buckets(os.getenv("QWEN4_QSA_BUCKETS"), max_len)
                if os.getenv("QWEN4_QSA_SHARED_SLOTS") == "1":
                    self._short_lookup = short_tables(budget, device)
                    self._short_slots = tuple(torch.empty_like(t[:capacity]) for t in self._short_lookup)
        self._graph_ple = (
            torch.zeros(max_requests, device=device, dtype=torch.int64),
            torch.zeros(max_requests, device=device, dtype=torch.bool),
            torch.zeros(max_requests, device=device, dtype=torch.int64),
        )
        self._graph_qsa_layers = tuple(
            layer for layer in self.qsa_prepared_input_adapter._layers if not layer.layer_name.startswith("mtp.")
        )
        self._graph_ple_layers = []
        from vllm_ascend.models.qwen4_exp.ple_embedding import AscendPLEHostEmbedding

        for layer in model.modules():
            embedding = getattr(layer, "ngram_embedding", None)
            if isinstance(embedding, AscendPLEHostEmbedding):
                embedding.init_310p_graph_rows(capacity, layer.ngram_heads, device)
                self._graph_ple_layers.append(layer)
        self._ple_hash_constants_cpu = {}

    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
        if not self.vllm_config.num_speculative_tokens:
            return

        request_indices = input_batch.idx_mapping_np
        offsets = self._num_accepted_tokens_cpu[request_indices] - 1
        rows = np.flatnonzero((offsets > 0) & (input_batch.num_scheduled_tokens == 1) & ~input_batch.is_prefilling_np)
        if not rows.size:
            return

        assert input_batch.block_tables_np is not None
        layers = self.vllm_config.compilation_config.static_forward_context
        for group, host_table in zip(kv_cache_config.kv_cache_groups, input_batch.block_tables_np, strict=True):
            for name in group.layer_names:
                layer = layers[name]
                if not _uses_310p_gdn(layer):
                    continue
                conv_state, ssm_state = layer.kv_cache
                history = layer.conv_kernel_size - 1
                for row in rows:
                    offset = int(offsets[row])
                    column = int(self._mamba_state_idx_cpu[request_indices[row]]) if self.mamba_prefix_caching else 0
                    base_slot = int(host_table[row, column])
                    accepted_slot = int(host_table[row, column + offset])
                    # A width-one step uses the base SSM slot and the first
                    # history window. PLE still needs the original accept count.
                    conv = conv_state[base_slot]
                    conv[:history].copy_(conv[offset : offset + history].clone())
                    ssm_state[base_slot].copy_(ssm_state[accepted_slot])

    def prepare_attn(self, *args, **kwargs):
        batch = args[0] if args else kwargs["input_batch"]
        capture = kwargs.get("for_capture", args[6] if len(args) > 6 else False)
        mode = kwargs.get("cudagraph_mode", args[1] if len(args) > 1 else None)
        active = self._decode_graph and (mode == CUDAGraphMode.FULL or capture)
        self._replay_short_qsa = False
        self._replay_qsa_limit = 0
        if (OPTIMIZED and active and not capture and self._graph_long_qsa is not None
                and batch.pcp is None and not getattr(batch,"is_dummy",False)
                and batch.num_reqs == batch.num_reqs_after_padding == 1
                and batch.num_tokens == batch.num_tokens_after_padding == 2
                and not batch.is_prefilling_np.any()
                and batch.num_draft_tokens_per_req is not None
                and batch.num_draft_tokens_per_req[0] == 1):
            from .replay_index import replay_groups
            if len(args)>4:
                args=(*args[:4],replay_groups(self,args[4]),*args[5:])
            else:
                kwargs["attn_groups"]=replay_groups(self,kwargs["attn_groups"])
        metadata = super().prepare_attn(*args, **kwargs)
        for layer in getattr(self, "_graph_ple_layers", ()):
            layer.ngram_embedding.use_310p_graph_rows = active
        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

        if OPTIMIZED and self._decode_graph and not capture and batch.num_reqs == 1 and self._graph_long_qsa is not None:
            start = int(batch.num_computed_tokens_np[0])
            if start >= self._tp2_limit - 4:
                print('P18_TAIL', start, batch.num_tokens, active, flush=True)
            if start + batch.num_tokens > self._tp2_limit:
                raise ValueError('long verify cannot access the scheduler reserve')
            if self._short_graph_enabled and active and not getattr(batch, "is_dummy", False):
                from .hybrid_graph import graph_limit

                budget = self._graph_arange.numel()
                self._replay_qsa_limit = graph_limit(batch, budget, self._qsa_buckets)
                self._replay_short_qsa = self._replay_qsa_limit == budget
        if not active:
            if DEVICE_QSA_METADATA and not capture:
                from .qsa_fallback import bind_target_step

                bind_target_step(batch, metadata, self.qsa_prepared_input_adapter._layers)
            if (STABLE_BATCH and batch.num_reqs > 1 and batch.num_tokens > MAX_VERIFY_WIDTH
                    and not getattr(batch, "is_dummy", False)):
                from .execution import moe_splits
                from .ple import _ple_sum_splits

                # Schedule mixed batches once, using the host lengths already
                # supplied by vLLM. The actual dot products stay on device.
                for item in metadata.values():
                    if isinstance(item, PleShortConvAttentionMetadata):
                        lengths = batch.num_scheduled_tokens[:batch.num_reqs]
                        item.ple_310_sum_splits = _ple_sum_splits(lengths)
                        item.moe_310_splits = moe_splits(
                            lengths, batch.prefill_len_np[:batch.num_reqs], batch.is_prefilling_np[:batch.num_reqs],
                            expert_parallel=self.vllm_config.parallel_config.enable_expert_parallel,
                        )
                        break
            if not capture and self.vllm_config.num_speculative_tokens:
                accepted = self._num_accepted_tokens_cpu[batch.idx_mapping_np]
                scheduled = batch.num_scheduled_tokens
                # A width-one row is not a verify row on this runner. The
                # upstream PLE builder preserves their relative request order.
                offsets = [int(count) - 1 for count in accepted[scheduled == 1]]
                if any(offsets):
                    for item in metadata.values():
                        if isinstance(item, PleShortConvAttentionMetadata) and item.num_decodes:
                            item.ple_310_decode_offsets = offsets[: item.num_decodes]
            return metadata
        tokens = batch.num_tokens_after_padding
        if tokens > self._graph_qsa[0].numel():
            raise ValueError("310P Qwen4 Decode ACLGraph exceeds its configured capacity")
        qsa_inputs = tuple(t[:tokens] for t in self._graph_qsa)
        slot, indices, visible = qsa_inputs
        live = 0 if capture else batch.num_tokens
        if live < tokens:
            slot[live:].zero_()
            indices[live:].zero_()
            visible[live:].zero_()
            visible[live:, 0] = True
        long_inputs = self._graph_long_qsa
        if capture and self._capture_short_qsa and long_inputs is not None:
            # 捕获时将不可变的顺序组号写进短图，长短图共用原始环、压缩索引和 KV。
            if self._short_lookup is None:
                long_inputs = (*long_inputs, self._graph_arange[:self._graph_arange.numel() // 4])
            else:
                # 捕获预热也会执行 gather，须先填入合法的槽号和非空可见掩码。
                for table_data, dst in zip(self._short_lookup, self._short_slots):
                    dst.copy_(table_data[:tokens])
                long_inputs = (*long_inputs, *self._short_slots)
        elif capture and self._capture_qsa_limit and long_inputs is not None:
            # 仅缩短打分范围。压缩索引始终写入全宽地址，换档不重建历史。
            long_inputs = (*long_inputs, self._graph_group_columns[:self._capture_qsa_limit // 4])
        if long_inputs is not None and live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            compressed = metadata[layer.indexer.compressed_key_cache.prefix]
            pos, raw_page, main_slot, kv_rows, group_rows = long_inputs[:5]
            if live != tokens or tokens != pos.numel() or batch.num_reqs != 1:
                raise ValueError("long verify requires one full, unpadded request")
            pos.copy_(side.logical_positions[:live])
            if OPTIMIZED:
                long_inputs[5].copy_(self._group_lookup.index_select(0, pos))
                if self._replay_short_qsa and self._short_lookup is not None:
                    # 来自同一批次的实际逻辑位置。拒绝草稿时允许重新访问上一行。
                    for table_data, dst in zip(self._short_lookup, self._short_slots):
                        dst.copy_(table_data.index_select(0, pos))
            raw_page.copy_(side.block_table[0, :1])
            main_slot.copy_(main.slot_mapping[:live])
            page = layer.kv_cache[0].shape[1]
            group_cache = layer.indexer.compressed_key_cache.kv_cache
            group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]
            if not OPTIMIZED:
                from .qsa_fallback import refresh_rows

                refresh_rows(kv_rows, self._graph_main_columns, main.block_table[0], page, pos[-1:],
                             layouts=self._graph_row_layouts)
                # Only completed groups own a slot, including near a page boundary.
                last_group = ((pos[-1:] + 1) // 4 - 1).clamp_min(0)
                refresh_rows(group_rows, self._graph_group_columns, compressed.block_table[0],
                             group_page, last_group, layouts=self._graph_row_layouts)
                if not self._generic_replayed:
                    print("QWEN4_GENERIC_REPLAY", tokens, page, group_page, flush=True)
                    self._generic_replayed = True
            elif page!=1152 or group_page!=288:
                raise ValueError("unexpected linear QSA page sizes")
        elif live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            page = layer.kv_cache[0].shape[1]
            if int(batch.seq_lens_np[: batch.num_reqs].max()) > self._graph_arange.numel():
                raise ValueError("310P Qwen4 Decode ACLGraph exceeds the dense QSA budget")
            pos = side.logical_positions[:live].long().unsqueeze(1)
            req = side.token_to_req[:live].long()
            visible[:live].copy_(self._graph_arange <= pos)
            col = torch.minimum(self._graph_arange, pos)
            pages = main.block_table.index_select(0, req).gather(1, col // page)
            indices[:live].copy_(pages * page + col % page)
            slot[:live].copy_(main.slot_mapping[:live])
        for layer in self._graph_qsa_layers:
            if long_inputs is None:
                metadata[layer.layer_name].qsa_310_graph_inputs = qsa_inputs
            else:
                metadata[layer.layer_name].qsa_310_long_graph_inputs = long_inputs
        rows = batch.num_reqs_after_padding
        if rows == 0 or tokens % rows or not 1 <= tokens // rows <= self._graph_query_len:
            raise ValueError("310P Qwen4 Decode ACLGraph requires uniform query widths")
        ple_inputs = tuple(t[:rows] for t in self._graph_ple)
        conv_slot, initial, accepted_offset = ple_inputs
        for item in metadata.values():
            if not isinstance(item, PleShortConvAttentionMetadata):
                continue
            conv_slot.zero_()
            initial.zero_()
            accepted_offset.zero_()
            if not capture:
                if item.spec_state_indices_tensor is not None:
                    states = item.spec_state_indices_tensor[:rows].reshape(-1)
                    accepted = item.num_accepted_tokens[:rows]
                    accepted_offset[: accepted.numel()].copy_((accepted - 1).clamp(0, self._graph_query_len - 1))
                    initial[: states.numel()].fill_(True)
                else:
                    states = item.state_indices_tensor[:rows].reshape(-1)
                    flags = item.has_initial_states_d
                    if flags is None:
                        initial[: states.numel()].fill_(True)
                    else:
                        initial[: min(rows, flags.numel())].copy_(flags[:rows])
                conv_slot[: states.numel()].copy_(states.clamp_min(0))
                initial.logical_and_(conv_slot > 0)
            item.ple_310_graph_inputs = ple_inputs
        return metadata

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)

        context = self.ngram_context
        num_reqs = input_batch.num_reqs
        self._ple_history_cpu = None
        context[num_reqs:].fill_(self.ngram_eos_token_id)
        if not num_reqs:
            return context

        # The 310P runner advances lengths and accepted token history on the
        # host. Read the same snapshot as input preparation, before replay.
        requests = input_batch.idx_mapping_np[:num_reqs]
        starts = input_batch.num_computed_tokens_np[:num_reqs]
        offsets = np.arange(-self.ngram_context_len, 0)
        indices = starts[:, None] + offsets
        history = req_states.all_token_ids.cpu[requests[:, None], np.maximum(indices, 0)]
        history.masked_fill_(torch.from_numpy(indices < 0), self.ngram_eos_token_id)
        self._ple_history_cpu = history
        context[:num_reqs].copy_(history)
        return context

    def prepare_inputs(self, input_batch, req_states):
        import os

        reuse_history = (
            OPTIMIZED
            and os.getenv("VLLM_310P_HYBRID") == "1"
            and os.getenv("QWEN4_PREFILL", "p96") == "p96"
            and self.vllm_config.num_speculative_tokens == 1
            and input_batch.pcp is None
            and not getattr(input_batch, "is_dummy", False)
            and input_batch.num_reqs == input_batch.num_reqs_after_padding == 1
            and input_batch.num_tokens == input_batch.num_tokens_after_padding == 2
            and not input_batch.is_prefilling_np[0]
            and input_batch.num_draft_tokens_per_req is not None
            and input_batch.num_draft_tokens_per_req[0] == 1
            and tuple(input_batch.query_start_loc_np) == (0, 2)
        )
        if reuse_history:
            # 只接受本轮 _prepare_ngram_context 产生的快照，不能沿用上一条请求的历史。
            self._ple_history_cpu = None
        inputs = super().prepare_inputs(input_batch, req_states)
        hash_inputs = (
            input_batch.input_ids[: input_batch.num_tokens_after_padding],
            inputs.get("query_start_loc"),
            inputs.get("ngram_context"),
        )
        for layer in getattr(self, "_graph_ple_layers", ()):
            embedding = layer.ngram_embedding
            if embedding.use_310p_graph_rows:
                from .ple import ple_ngram_ids

                if layer not in self._ple_hash_constants_cpu:
                    # These checkpoint buffers are immutable during inference.
                    self._ple_hash_constants_cpu[layer] = tuple(
                        value.to("cpu", copy=True)
                        for value in (layer.layer_multipliers, layer.ngram_heads_vocab_sizes, layer.ngram_heads_offsets)
                    )
                if reuse_history and self._ple_history_cpu is not None:
                    # 主机的草稿位可能只是占位符。设备补好两枚真实 token 后只读一次，
                    # 各 PLE 层共用本轮的 CPU 输入，模型前向仍使用原来的设备张量。
                    hash_inputs = (
                        hash_inputs[0].to(device="cpu", dtype=torch.int64),
                        torch.from_numpy(input_batch.query_start_loc_np).long(),
                        self._ple_history_cpu.long(),
                    )
                    reuse_history = False
                    if not getattr(self, "_logged_history_reuse", False):
                        print("HYBRID_PLE_HISTORY_CPU", flush=True)
                        self._logged_history_reuse = True
                elif (
                    input_batch.pcp is None
                    and not getattr(input_batch, "is_dummy", False)
                    and not self.vllm_config.num_speculative_tokens
                    and input_batch.num_reqs == input_batch.num_tokens
                    and not input_batch.is_prefilling_np.any()
                    and self._ple_history_cpu is not None
                ):
                    # The sampler has already committed these IDs to the CPU
                    # request state. Device input preparation uses the same IDs.
                    tokens = torch.zeros(input_batch.num_tokens_after_padding, dtype=torch.int64)
                    tokens[: input_batch.num_reqs] = req_states.last_sampled_tokens_cpu[
                        input_batch.idx_mapping_np[: input_batch.num_reqs], 0
                    ]
                    history = self._ple_history_cpu
                    padding = self.ngram_context.shape[0] - history.shape[0]
                    if padding:
                        history = torch.nn.functional.pad(history, (0, 0, 0, padding), value=layer.eos_token_id)
                    hash_inputs = (tokens, torch.from_numpy(input_batch.query_start_loc_np), history)
                ids = ple_ngram_ids(
                    *hash_inputs,
                    *self._ple_hash_constants_cpu[layer],
                    layer.eos_token_id,
                    layer.heads_per_ngram,
                    return_cpu=True,
                )
                embedding.stage_310p_graph_rows(
                    ids,
                    cacheable=not getattr(input_batch, "is_dummy", False) and not input_batch.is_prefilling_np.any(),
                )
        return inputs
