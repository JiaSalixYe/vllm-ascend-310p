# SPDX-License-Identifier: Apache-2.0
# Modified for optional device-side Qwen4 draft preparation and TP-local argmax.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# mypy: ignore-errors

"""310P MTP speculator with optional device-side multi-step Qwen4 preparation.

Target path aligns with MRv1 concurrent uniform SpecDecoding FULL (hybrid
``prepare_attn`` actual/pad split). Draft-prefill FULL (K=1) uses
``AutoRegressiveAclGraphManager310`` with SpecDecoding capture (splitfuse).
Qwen4 can replay an independent draft forward for a single generic request.
"""

from __future__ import annotations

import copy
import os
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2.spec_utils import (
    get_async_mtp_commit,
    prepare_decode_inputs_cpu,
    set_async_mtp_commit,
    set_draft_step_host,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory
from vllm_ascend.worker.v2.spec_decode.mtp import get_mtp_draft_parallel_config
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


def _prepare_second_draft(buffers, draft_ids, target_lens, rejected, sample_positions,
                          max_len, advance, query_offsets):
    """One draft token per active request, using only device tensors."""
    n = draft_ids.shape[0]
    lengths = target_lens[:n] - rejected[:n]
    if advance:
        lengths.add_(1).clamp_max_(max_len)
        buffers.positions[:n].add_(1).clamp_max_(max_len - 1)
    sample_positions[:n].add_(1)
    buffers.input_ids[:n].copy_(draft_ids)
    buffers.seq_lens[:n].copy_(lengths)
    buffers.seq_lens[n:].zero_()
    buffers.query_start_loc[:n + 1].copy_(query_offsets[:n + 1])
    buffers.query_start_loc[n + 1:].fill_(n)


def _single_draft_pages(tables, max_len):
    """Cache physical-minus-logical offsets for single-request decode."""
    gathered = getattr(tables, "_gather_cache_result", None)
    version = getattr(tables, "_table_version", None)
    if not gathered or version is None:
        return None
    # The 310P gather replaces the tuple on request reorder or page changes.
    # Dummy runs can also clear its storage and bump the version in place.
    previous = getattr(tables, "_qwen4_draft_pages", None)
    if previous is not None and previous[0] is gathered and previous[1] == (version, max_len):
        return previous[2]
    enabled = tables._slot_mapping_enabled
    if not any(enabled):
        return None
    first = enabled.index(True)
    sizes = tables.kernel_block_sizes[first:]
    stride = min(sizes)
    if not all(enabled[first:]) or any(stride < size < max_len for size in sizes):
        return None
    count = (max_len + stride - 1) // stride
    if any(size == stride and table.shape[1] < count
           for table, size in zip(gathered[first:], sizes, strict=True)):
        return None
    starts = torch.arange(count, device=gathered[first].device, dtype=torch.int32) * stride
    offsets = []
    for pages, size in zip(gathered[first:], sizes, strict=True):
        if size == stride:
            offsets.append(pages[0, :count] * size - starts)
        else:
            offsets.append((pages[0, :1] * size).expand(count))
    plan = (first, stride, torch.stack(offsets))
    tables._qwen4_draft_pages = (gathered, (version, max_len), plan)
    return plan


def _second_draft_slots(tables, request_ids, positions, padded, pad_slot, max_len):
    """Use the target's batch-ordered device pages, never reindex them by request ID."""
    n = request_ids.shape[0]
    if not n <= padded <= tables.slot_mappings.shape[1]:
        raise ValueError("Invalid second draft slot capacity")
    slots = tables.slot_mappings[:, :padded]
    slots.fill_(pad_slot)
    if not n:
        return slots
    inactive = request_ids < 0
    pos = positions[:n].masked_fill(inactive, 0).int()
    if n == 1 and padded == 1:
        plan = _single_draft_pages(tables, max_len)
        if plan is not None:
            first, stride, offsets = plan
            values = offsets.index_select(1, (pos // stride).long()) + pos
            slots[first:].copy_(values.masked_fill_(inactive, pad_slot))
            return slots
    # Different cache groups can share a page size, but never a page ID.
    offsets = {}
    for dst, pages, size, enabled in zip(
        slots, tables.input_block_tables, tables.kernel_block_sizes,
        tables._slot_mapping_enabled, strict=True,
    ):
        if not enabled:
            continue
        if size >= max_len:
            # A sequence fits on the first page of each state group.
            blocks, within = pages[:n, 0], pos
        else:
            if size not in offsets:
                offsets[size] = ((pos // size).long().unsqueeze(1), pos % size)
            columns, within = offsets[size]
            blocks = pages[:n].gather(1, columns).squeeze(1)
        values = blocks * size + within
        dst[:n].copy_(values.masked_fill_(inactive, pad_slot))
    return slots


def _tp2_draft_reduction(spec_config, tp_size, use_dcp):
    # 仅绑定模型方法还不够，MRv2 的 sample_draft 也必须启用局部归约分支。
    requested = os.getenv("QWEN4_TP2_DRAFT_REDUCE") == "1"
    enabled = spec_config is not None and spec_config.use_local_argmax_reduction
    if requested != enabled:
        raise ValueError("TP2 草稿归约开关必须与 use_local_argmax_reduction 同步")
    if requested and (tp_size != 2 or use_dcp or spec_config.num_speculative_tokens != 1
                      or spec_config.draft_sample_method != "greedy"
                      or "Qwen4ExpMTP" not in spec_config.draft_model_config.architectures):
        raise ValueError("TP2 草稿局部归约只支持无 DCP 的 Qwen4 K=1 贪心草稿")
    return requested


def _install_local_argmax(draft, target, tp_size):
    """Bind the pinned vLLM reduction only on this draft, never on a shared head."""
    head = draft.lm_head
    processor = draft.logits_processor
    if draft is target or tp_size < 2 or head.tp_size != tp_size:
        raise ValueError("Local draft argmax requires a separate, TP-sharded Qwen4 draft")
    if head.weight.device.type != "npu" or not callable(getattr(processor, "get_top_tokens", None)):
        raise RuntimeError("Local draft argmax needs the pinned vLLM logits processor on NPU")
    # vLLM communicates global IDs as FP32 alongside the winning score.
    if not 0 < processor.org_vocab_size <= 2**24:
        raise ValueError("Draft vocabulary IDs must fit exactly in FP32")
    reported = False

    def get_top_tokens(hidden_states):
        nonlocal reported
        # The processor masks padding and respects shard offsets, scaling and
        # soft-capping. The global TP group exchanges two FP32 values per row.
        ids = processor.get_top_tokens(head, hidden_states)
        if not reported:
            print(f"QWEN4_MTP_LOCAL_ARGMAX TP={tp_size} device={ids.device.type}", flush=True)
            reported = True
        return ids

    draft.get_top_tokens = get_top_tokens


class AscendMTPSpeculator310(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator for 310P MRv2 (Triton-free draft loop)."""

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Qwen4 captures only the model forward with private QSA buffers,
        # leaving sampling, rejection handling and variable batches eager.
        if "Qwen4ExpMTP" in self.speculative_config.draft_model_config.architectures:
            cudagraph_mode = CUDAGraphMode.NONE
        super().init_cudagraph_manager(cudagraph_mode)

    def _create_draft_vllm_config(self) -> VllmConfig:
        draft_model_config = self.speculative_config.draft_model_config
        # Draft MTP ModelConfig often carries a *callable* hf_overrides composed by
        # SpeculativeConfig.compose_draft_hf_overrides (e.g. Qwen3 legacy normalizer).
        # Ascend W8A8 has no HF quantization_config; platform auto-detect re-runs
        # get_quant_config during VllmConfig.replace(), which requires dict overrides.
        # Copy so we do not mutate the shared SpeculativeConfig.draft_model_config.
        model_config_for_vllm = draft_model_config
        if not isinstance(getattr(draft_model_config, "hf_overrides", None), dict):
            model_config_for_vllm = copy.copy(draft_model_config)
            model_config_for_vllm.hf_overrides = {}

        parallel_config = get_mtp_draft_parallel_config(self.vllm_config)
        engram_config = self.vllm_config.engram_config
        if "Qwen4ExpMTP" in draft_model_config.architectures:
            # The draft head has no PLE layer. Keep CPU offload on the target.
            engram_config = None
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=model_config_for_vllm,
            parallel_config=parallel_config,
            quant_config=self.vllm_config.quant_config,
            engram_config=engram_config,
        )

        target_path = os.path.realpath(self.vllm_config.model_config.model)
        draft_path = os.path.realpath(draft_model_config.model)
        if target_path == draft_path and self.vllm_config.quant_config is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                quant_config=self.vllm_config.quant_config,
            )
        return draft_vllm_config

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.draft_vllm_config)
        from vllm_ascend._310p.models.qwen4_exp.execution import OPTIMIZED

        spec_config = self.vllm_config.speculative_config
        if OPTIMIZED:
            from vllm_ascend._310p.models.qwen4_exp.draft import install

            local = _tp2_draft_reduction(
                spec_config, self.vllm_config.parallel_config.tensor_parallel_size, self.use_dcp
            )
            install(draft_model, target_model, local_argmax=local)
        elif (spec_config is not None and spec_config.use_local_argmax_reduction
                and "Qwen4ExpMTP" in spec_config.draft_model_config.architectures):
            if self.use_dcp or spec_config.draft_sample_method != "greedy":
                raise ValueError("Local Qwen4 argmax requires generic greedy MTP without DCP")
            _install_local_argmax(draft_model, target_model, self.vllm_config.parallel_config.tensor_parallel_size)
        else:
            # Keep vLLM's vocabulary sharding and exact draft projection.
            print("QWEN4_GENERIC_MTP native draft logits", flush=True)
        self._device_second_draft = (
            not OPTIMIZED
            and os.getenv("QWEN4_MTP_PREPARE") == "npu"
            and spec_config is not None and spec_config.num_speculative_tokens > 1
            and "Qwen4ExpMTP" in spec_config.draft_model_config.architectures
            and not self.use_dcp
        )
        if self._device_second_draft:
            qsl = self.input_buffers.query_start_loc
            if qsl.device.type != "npu":
                raise RuntimeError("Qwen4 second draft requires NPU input buffers")
            self._draft_offsets = torch.arange(qsl.numel(), device=qsl.device, dtype=qsl.dtype)
        self._draft_graphs = None
        self._draft_pages = None
        self._next_graph = None
        if not OPTIMIZED and os.getenv("QWEN4_MTP_DRAFT") == "graph":
            if (spec_config is None or "Qwen4ExpMTP" not in spec_config.draft_model_config.architectures
                    or self.use_dcp or self.pcp_manager is not None or self.dp_size != 1
                    or self.vllm_config.model_config.enforce_eager or self.max_model_len <= 2048
                    or (spec_config.num_speculative_tokens > 1 and not self._device_second_draft)):
                raise ValueError("Draft graphs require generic Qwen4 graph MTP and device-side draft preparation")
            layers = tuple(draft_model.model._iter_qsa_attentions())
            if len(layers) != 1 or layers[0].indexer.compress_ratio != 4:
                raise ValueError("Qwen4 draft graphs require one QSA layer with compression ratio four")
            self._draft_layer = layers[0]
            self._draft_graphs = {}
        draft_hf_config = spec_config.draft_model_config.hf_config if spec_config is not None else None
        self.share_mtp_topk_indices = (
            getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def _as_numpy_host(self, value: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value.astype(np.int64, copy=False)
        if value.device.type == "cpu":
            return value.detach().numpy().astype(np.int64, copy=False)
        # Sync D2H is illegal while an NPU stream is capturing (GLOBAL mode).
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "310P draft slot_mapping cannot D2H while the NPU stream is capturing; "
                "prepare host mirrors outside ACLGraph capture."
            )
        return value.detach().cpu().numpy().astype(np.int64, copy=False)

    def _compute_draft_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
    ) -> dict[str, torch.Tensor]:
        idx_mapping_np = self._as_numpy_host(idx_mapping)
        query_start_loc_np = self._as_numpy_host(query_start_loc)
        positions_np = self._as_numpy_host(positions)
        slot_mappings = self.block_tables.compute_slot_mappings(
            idx_mapping_np,  # type: ignore[arg-type]
            query_start_loc_np,  # type: ignore[arg-type]
            positions_np,  # type: ignore[arg-type]
            num_tokens_padded=num_tokens_padded,
        )
        return build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)

    @contextmanager
    def _rope_position_flag_310p(self):
        AscendRotaryEmbedding310.set_rope_position_flag_310p(True)
        try:
            yield
        finally:
            AscendRotaryEmbedding310.set_rope_position_flag_310p(False)

    def capture(self) -> None:
        """Capture draft-prefill FULL + per-step draft-decode FULL on 310P."""
        self.last_token_indices.zero_()
        logger.info(
            "Capturing 310P MTP draft ACLGraph (draft-prefill FULL + SpecDecoding; draft-decode per-step FULL)."
        )
        super().capture()

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._rope_position_flag_310p():
            if self._next_graph is not None:
                return self._next_graph.replay_next(self, self._draft_pages)
            if (self._draft_graphs is not None and not self._eplb_dummy_run
                    and attn_metadata is not None and num_tokens_across_dp is None and mm_inputs is None
                    and not torch.npu.is_current_stream_capturing()):
                from vllm_ascend._310p.models.qwen4_exp.draft_graph import DraftGraph, eligible

                if eligible(self.input_batch, self.num_speculative_steps, num_tokens):
                    if num_tokens not in self._draft_graphs:
                        self._draft_graphs[num_tokens] = DraftGraph(self, self._draft_layer, num_tokens)
                    return self._draft_graphs[num_tokens].run(self, super()._run_model, attn_metadata, slot_mappings)
            if (num_tokens == 4096 and attn_metadata is not None and mm_inputs is None
                    and os.getenv("QWEN4_PREFILL", "p96") in ("p96", "p101") and cudagraph_runtime_mode == CUDAGraphMode.NONE
                    and not torch.npu.is_current_stream_capturing()):
                from vllm_ascend._310p.models.qwen4_exp.draft import tail_scope
                with tail_scope(self):
                    return super()._run_model(num_tokens, attn_metadata, slot_mappings,
                                              num_tokens_across_dp, cudagraph_runtime_mode, mm_inputs)
            return super()._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
            )

    def _calc_next_seq_lens_cpu(self, seq_lens_cpu, num_reqs, num_reqs_padded, step):
        """Match prepare_decode_inputs: seq = target - rejected + step."""
        next_seqs_cpu = seq_lens_cpu[:num_reqs_padded].clone()
        rejected = getattr(self, "_last_num_rejected_cpu", None)
        if rejected is not None and rejected.numel() >= num_reqs:
            next_seqs_cpu[:num_reqs] = next_seqs_cpu[:num_reqs] - rejected[:num_reqs].to(next_seqs_cpu.dtype)
        next_seqs_cpu = torch.clamp(next_seqs_cpu + step, max=self.max_model_len)
        next_seqs_cpu[num_reqs:].fill_(0)
        return next_seqs_cpu

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        cg_mode: CUDAGraphMode,
        num_query_per_req: int = 1,
        causal: bool = True,
        query_start_loc_np: np.ndarray | None = None,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Keep the legacy metadata entry point for 310P draft graphs."""
        assert self.input_batch is not None
        seq_lens_cpu = None
        is_prefilling = torch.from_numpy(self.input_batch.is_prefilling_np)
        if self.use_dcp:
            assert self.dcp_manager is not None
            seq_lens_cpu, is_prefilling = self.dcp_manager.prepare_draft_dcp_metadata_inputs(
                target_seq_lens_cpu=self._get_seq_lens_cpu(num_reqs_padded),
                is_prefilling=is_prefilling,
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                step=step,
                max_model_len=self.max_model_len,
            )

        with build_attn_metadata_factory(
            self.input_buffers.positions,
            num_tokens_padded,
            is_prefilling,
            seq_lens_cpu=seq_lens_cpu,
            parallel_config=self.draft_vllm_config.parallel_config,
        ):
            # The upstream builders now take a batch descriptor. Preserve the
            # 310P call sites while routing through the current Ascend hooks.
            batch_desc = BatchExecutionDescriptor(
                cg_mode=cg_mode,
                num_tokens=num_tokens_padded,
                num_reqs=num_reqs_padded,
            )
            if query_start_loc_np is not None:
                attn_metadata = self._build_attn_metadata(
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    query_start_loc_np=query_start_loc_np,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                    causal=causal,
                    dcp_local_seq_lens=dcp_local_seq_lens,
                )
            else:
                attn_metadata = self._build_uniform_attn_metadata(
                    batch_desc=batch_desc,
                    num_reqs=num_reqs,
                    num_query_per_req=num_query_per_req,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                    causal=causal,
                    dcp_local_seq_lens=dcp_local_seq_lens,
                )
        if attn_metadata is not None:
            # Align with draft ACLGraph capture: q_len>1 / step0 → SpecDecoding
            # (splitfuse); single-token draft-decode → DecodeOnly (PA).
            q_len = num_tokens_padded // max(num_reqs_padded, 1) if num_reqs_padded else 1
            use_spec_decoding = step == 0 or num_query_per_req > 1 or q_len > 1
            draft_attn_state = (
                AscendAttentionState.SpecDecoding if use_spec_decoding else AscendAttentionState.DecodeOnly
            )
            for metadata in attn_metadata.values():
                if metadata is None:
                    continue
                metadata.attn_state = draft_attn_state

            # Step 0 is draft prefill; only decode steps update CPU lengths.
            if step > 0:
                self._update_decode_attn_metadata(attn_metadata, step, num_reqs)
        return attn_metadata

    def _prepare_decode_inputs(
        self,
        input_batch: Any,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
    ) -> None:
        """Override upstream Triton _prepare_decode_inputs_kernel for 310P."""
        del skip_attn
        if self._device_second_draft:
            if any(t.device != self._draft_offsets.device for t in (
                self.draft_tokens, input_batch.seq_lens, num_rejected, self.sample_src_positions,
            )):
                raise RuntimeError("Qwen4 second draft inputs must share one NPU")
            _prepare_second_draft(
                self.input_buffers, self.draft_tokens[:num_reqs, 0], input_batch.seq_lens,
                num_rejected, self.sample_src_positions, self.max_model_len,
                self.advance_draft_positions, self._draft_offsets,
            )
        else:
            prepare_decode_inputs_cpu(
                self.draft_tokens[:num_reqs, 0],
                input_batch.seq_lens,
                num_rejected,
                self.input_buffers,
                self.sample_src_positions,
                self.max_model_len,
                self.max_num_reqs,
                self.advance_draft_positions,
            )
        num_tokens_padded = getattr(batch_desc, "num_tokens", num_reqs) if batch_desc is not None else num_reqs
        num_tokens_padded = min(num_tokens_padded, self.input_buffers.input_ids.shape[0])
        if num_tokens_padded > num_reqs:
            # FULL decode graphs embed padded rows as well. Clear them after the
            # prefix copy so stale step-0 IDs (or 310P unaligned tail writes)
            # are never embedded.
            self.input_buffers.input_ids[num_reqs:num_tokens_padded].zero_()

    @torch.inference_mode()
    def propose(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        # A draft may only follow pages resolved during this very proposal.
        try:
            return self._propose_310p(*args, **kwargs)
        finally:
            self._draft_pages = None

    def _propose_310p(self, *args, **kwargs):
        if get_async_mtp_commit() is not None:
            # Async MTP step 0 prepares inputs on device; skip pre-step0 host D2H.
            return super().propose(*args, **kwargs)
        num_rejected = kwargs.get("num_rejected")
        if num_rejected is None and len(args) >= 7:
            num_rejected = args[6]
        # Prefer host mirror published by postprocess_sampled (already synced).
        # Avoid an extra device→host copy on every MTP propose.
        if getattr(self, "_last_num_rejected_cpu", None) is None and isinstance(num_rejected, torch.Tensor):
            if num_rejected.device.type == "cpu":
                self._last_num_rejected_cpu = num_rejected
            else:
                self._last_num_rejected_cpu = num_rejected.detach().to("cpu")
        return super().propose(*args, **kwargs)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        num_speculative_steps: int | None = None,
    ) -> None:
        """Skip Ascend metadata H2D under ACLGraph capture (pageable memcpy ban)."""
        # Call GPU AR generate_draft (sample + update_draft_inputs) without the
        # Ascend post-step ``seq_lens_cpu.copy_`` which is illegal while capturing.
        TargetDependentARSpeculator._decode(
            self,
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            # vLLM #60335 added `num_speculative_steps` on main.
            num_speculative_steps,
        )
        if attn_metadata is None or torch.npu.is_current_stream_capturing():
            return
        self._update_decode_attn_metadata(attn_metadata, 1, num_reqs)

    def _set_draft_step(self, step: int) -> None:
        self.current_draft_step.fill_(step)
        set_draft_step_host(step)

    # #60989 invokes _decode through the new shared AR loop.
    _decode = _generate_draft

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor | None = None,
        num_speculative_steps: int | None = None,
    ) -> None:
        """K>1 draft decode with per-step slot mappings."""
        commit = get_async_mtp_commit()
        if commit is not None:
            commit()
            set_async_mtp_commit(None)

        assert num_speculative_steps is not None
        # The upstream full-step graph only writes draft_tokens[:, 1]. Our
        # separate forward-only graphs leave sampling and advancement outside.
        use_full = batch_desc.cg_mode == CUDAGraphMode.FULL and num_speculative_steps <= 2
        draft_cg_mode = CUDAGraphMode.FULL if use_full else CUDAGraphMode.NONE
        attn_metadata = None
        slot_mappings_by_layer = None
        seq_ub = None
        # vLLM #60335 passes the per-batch step count on main.
        for step in range(1, num_speculative_steps):
            if (self._draft_pages is not None and not skip_attn and not use_full and num_tokens_across_dp is None
                    and num_reqs == batch_desc.num_tokens == 1 and self.advance_draft_positions
                    and 1 in self._draft_graphs and self._draft_graphs[1].graph is not None):
                # The one-row replay needs only the live page tables and the
                # device sequence length. Keep upstream sampling and updates.
                self._set_draft_step(step)
                self._next_graph = self._draft_graphs[1]
                try:
                    self._generate_draft(1, 1, None, None, None, num_speculative_steps=num_speculative_steps)
                finally:
                    self._next_graph = None
                continue
            if not skip_attn and (self.advance_draft_positions or step == 1):
                # Only the upstream metadata builder needs the host upper
                # bound. A complete draft replay stays on the device buffers.
                if seq_ub is None:
                    assert seq_lens_cpu_upper_bound is not None
                    seq_ub = seq_lens_cpu_upper_bound
                    rejected = getattr(self, "_last_num_rejected_cpu", None)
                    if rejected is not None and rejected.numel() >= num_reqs:
                        seq_ub = seq_ub.clone()
                        seq_ub[:num_reqs] -= rejected[:num_reqs].to(seq_ub.dtype)
                    positions = self.input_buffers.positions[:num_reqs]
                    query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
                    idx_mapping = self.idx_mapping[:num_reqs]
                if self._device_second_draft:
                    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

                    slots = _second_draft_slots(
                        self.block_tables, idx_mapping, positions, batch_desc.num_tokens, PAD_SLOT_ID,
                        self.max_model_len,
                    )
                    slot_mappings_by_layer = build_slot_mappings_by_layer(slots, self.kv_cache_config)
                else:
                    slot_mappings_by_layer = self._compute_draft_slot_mappings(
                        idx_mapping, query_start_loc, positions, batch_desc.num_tokens,
                    )
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=batch_desc.num_reqs or num_reqs,
                    num_tokens_padded=batch_desc.num_tokens,
                    seq_lens_cpu_upper_bound=seq_ub,
                    step=step,
                    cg_mode=draft_cg_mode,
                )
                if attn_metadata is not None:
                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        seq_lens = getattr(meta, "seq_lens", None)
                        if seq_lens is not None and seq_lens.device != self.device:
                            meta.seq_lens = seq_lens.to(device=self.device, non_blocking=False)

            self._set_draft_step(step)
            if use_full:
                assert self.decode_cudagraph_manager is not None
                self._pending_draft_attn_metadata = attn_metadata
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                if attn_metadata is not None:
                    self._update_decode_attn_metadata(attn_metadata, 1, num_reqs)
            else:
                self._generate_draft(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    num_speculative_steps=num_speculative_steps,
                )
