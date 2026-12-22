# SPDX-License-Identifier: Apache-2.0
"""Single-request Qwen4 draft forwards. Sampling stays outside these graphs."""
from __future__ import annotations

from copy import copy

import torch


def eligible(batch, steps, width):
    """Only a complete, unpadded verify batch has the required cache layout."""
    return (
        batch is not None and not batch.is_dummy
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == steps + 1
        and batch.num_draft_tokens_per_req is not None
        and batch.num_draft_tokens_per_req[0] == steps
        and not batch.is_prefilling_np[0] and width in (1, steps + 1)
    )


class PageRows:
    """Precompute logical pages, never physical IDs. Pages can change every call."""

    def __init__(self, length, page, device):
        self.page = page
        self.columns = torch.arange(length, device=device, dtype=torch.long)
        self.pages = self.columns // page
        self.rows = torch.empty_like(self.columns)

    def refresh(self, table, last):
        # Clamp before the gather. Even the final partial page need not be
        # allocated yet, especially in the compressed indexer's block table.
        live = torch.minimum(self.columns, last)
        pages = self.pages.index_select(0, live)
        physical = table.index_select(0, pages).long()
        self.rows.copy_(live + (physical - pages) * self.page)


class DraftGraph:
    """One graph per width, owning both the captured inputs and the outputs."""

    def __init__(self, spec, layer, width):
        self.layer = layer
        self.width = width
        device = spec.input_buffers.positions.device
        limit = spec.max_model_len
        groups = layer.indexer.compressed_key_cache.kv_cache
        group_page = groups.shape[2] if groups.shape[1] == 1 else groups.shape[1]
        self.kv = PageRows(limit, layer.kv_cache[0].shape[1], device)
        self.groups = PageRows((limit + 3) // 4, group_page, device)
        self.positions = torch.empty(width, device=device, dtype=torch.long)
        self.raw_page = torch.empty(1, device=device, dtype=torch.long)
        self.slots = torch.empty_like(self.positions)
        self.inputs = (self.positions, self.raw_page, self.slots, self.kv.rows, self.groups.rows)
        self.stream = torch.npu.Stream()
        self.addresses = self._addresses(spec)
        self.warmups = 2
        self.graph = None
        self.output = None
        self.reused = False

    def _addresses(self, spec):
        indexer = self.layer.indexer
        # The vLLM speculator owns these persistent buffers. A replay must
        # never silently use a replaced tensor, even with the same shape.
        return tuple(t.data_ptr() for t in (
            spec.input_buffers.positions, spec.input_buffers.input_ids, spec.hidden_states,
            *self.layer.kv_cache, indexer.raw_key_cache.key_cache,
            indexer.raw_key_cache.rope_position_cache, indexer.compressed_key_cache.kv_cache,
        ) if t is not None)

    def _refresh(self, pages):
        main, raw, groups = pages
        last = self.positions[-1:]
        self.raw_page.copy_(raw[:1])
        self.kv.refresh(main, last)
        self.groups.refresh(groups, ((last + 1) // 4 - 1).clamp_min(0))

    def replay_next(self, spec, pages):
        # A single query is the causal suffix at seq_len - 1. seq_lens
        # already reflects rejections and the current draft position.
        self.positions.copy_(spec.input_buffers.seq_lens[:1]).sub_(1)
        self._refresh(pages)
        self.slots.copy_(self.kv.rows.index_select(0, self.positions))
        if not self.reused:
            print("QWEN4_DRAFT_REUSE", flush=True)
            self.reused = True
        return self._replay(spec)

    def _replay(self, spec):
        if self._addresses(spec) != self.addresses:
            raise RuntimeError("Qwen4 draft graph input or cache storage changed")
        self.graph.replay()
        return self.output

    def run(self, spec, forward, metadata, slots):
        layer = self.layer
        main = metadata[layer.layer_name]
        raw = metadata[layer.indexer.raw_key_cache.prefix]
        groups = metadata[layer.indexer.compressed_key_cache.prefix]
        if raw.num_actual_tokens != self.width or main.num_actual_tokens != self.width:
            raise RuntimeError("Qwen4 draft graph requires an unpadded query")
        pages = (main.block_table[0], raw.block_table[0], groups.block_table[0])
        existing = getattr(main, "qsa_310_long_graph_inputs", None)
        if existing is not None and self.width > 1:
            # The target already resolved the same rows for draft step zero.
            # Copy into private storage instead of modifying shared metadata.
            for dst, src in zip(self.inputs, existing, strict=True):
                dst.copy_(src)
        else:
            self.positions.copy_(raw.logical_positions[:self.width])
            self.slots.copy_(main.slot_mapping[:self.width])
            self._refresh(pages)
        if self.width > 1:
            spec._draft_pages = pages
        if self.graph is None:
            info = metadata.copy()
            info[layer.layer_name] = copy(main)
            info[layer.layer_name].qsa_310_long_graph_inputs = self.inputs
            if self.warmups:
                self.warmups -= 1
                return forward(self.width, info, slots, None)
            graph = torch.npu.NPUGraph()
            current = torch.npu.current_stream()
            self.stream.wait_stream(current)
            with torch.npu.graph(graph, stream=self.stream):
                self.output = forward(self.width, info, slots, None)
            current.wait_stream(self.stream)
            self.graph = graph
            print("QWEN4_DRAFT_GRAPH", self.width, flush=True)
        return self._replay(spec)
