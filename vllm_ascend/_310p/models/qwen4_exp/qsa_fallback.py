# Modified to optionally accelerate generic 310P prefill.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Torch reference for paged Qwen4 QSA on 310P."""

import math
import os

import torch

from .execution import MAX_VERIFY_WIDTH, REPLAY_BATCH, STABLE_BATCH
from .qsa import _attention_softmax

_SPARSE_ROWS_PER_TILE = 8
_BATCH_VERIFY = os.getenv("QWEN4_PATH") == "generic" and os.getenv("QWEN4_MTP_QSA") == "batch"


def _page_major_index_cache(cache):
    """Expose the physical manager page as [blocks, states, 1, dim]."""
    if cache.shape[1] == 1:
        cache = cache.transpose(1, 2)
    if cache.shape[2] != 1:
        raise ValueError(f"Expected a single QSA indexer K head, got {cache.shape}.")
    return cache


def _live_slots(slots):
    live = (slots >= 0).nonzero().flatten()
    return live, slots.index_select(0, live)


def _write_slots(cache, mapping, rows):
    live, slots = mapping
    width = cache.shape[1]
    rows = rows.index_select(0, live)
    if cache.shape[0] == 1 or cache.stride(0) == width * cache.stride(1):
        cache.view(-1, *cache.shape[2:]).index_copy_(0, slots, rows)
    else:
        cache[slots // width, slots % width] = rows


def scheduled_ranges(batch):
    """Reuse lengths already published by the synchronous 310P runner."""
    n, tokens = batch.num_reqs, batch.num_tokens
    # Adaptive verification can change the split on device after publishing
    # the host lengths, even if the total number of tokens is unchanged.
    if (n == 0 or batch.pcp is not None or getattr(batch, "is_dummy", False)
            or getattr(batch, "num_admitted_draft_tokens", None) is not None
            or n != batch.num_reqs_after_padding or tokens != batch.num_tokens_after_padding):
        return None
    starts = batch.query_start_loc_np
    if starts[0] != 0 or starts[n] != tokens:
        return None
    spans = []
    for req in range(n):
        first, stop = int(starts[req]), int(starts[req + 1])
        base = int(batch.num_computed_tokens_np[req])
        if (base < 0 or stop <= first or stop - first != batch.num_scheduled_tokens[req]
                or base + stop - first != batch.seq_lens_np[req]):
            return None
        # Use absolute batch indices in a constant-size range. Only the
        # slice [first:stop] describes this request. Never materialize IDs.
        spans.append((first, stop, range(base - first, base - first + tokens)))
    return tuple(spans)


class _TargetStep:
    """Keep only write indices shared by target layers in this forward."""

    def __init__(self, spans):
        self.spans = spans
        self.targets = set()
        self.layouts = {}

    def writes(self, main, raw, compressed, indexer):
        # Tensor objects are keyed by identity. Two same-shaped tables can
        # describe different physical pages, even within the same batch.
        ring = _page_major_index_cache(indexer.raw_key_cache.key_cache)
        groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
        layout = (main.slot_mapping, raw.slot_mapping, raw.logical_positions, compressed.block_table,
                  indexer.compress_ratio, ring.shape[1], groups.shape[1])
        return self.layouts.setdefault(layout, {})


def bind_target_step(batch, metadata, layers):
    # vLLM can reuse the same metadata object for the target and MTP. A
    # draft may already have rolled back rejected tokens on the same pages.
    spans = scheduled_ranges(batch)
    step = _TargetStep(spans) if spans else None
    for layer in layers:
        item = metadata.get(layer.layer_name)
        if item is None or getattr(layer, "is_mtp_qsa", False) or layer.layer_name.startswith("mtp."):
            continue
        item.qsa_310_step = step
        if step is not None:
            step.targets.add(layer.indexer.raw_key_cache.prefix)


def _update_indexer(indexer, hidden, positions, raw, compressed, spans, writes=None):
    query, token_key = indexer.project_qk(hidden, positions)
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_page_size = group_cache.shape[1]
    if positions.ndim == 1:
        position_rows = positions[:, None].expand(-1, 3)
    else:
        position_rows = positions.transpose(0, 1)
    device = hidden.device
    for req, (first, stop, logical) in enumerate(spans):
        if first == stop:
            continue
        start_pos = logical[first]
        first_close = first + (-start_pos - 1) % ratio
        raw_page = raw.block_table[req, 0].long()
        if first_close < stop:
            closes = torch.arange(first_close, stop, ratio, device=device)
            begin = (closes - ratio + 1)[:, None]
            rows = begin + torch.arange(ratio, device=device)
            ring_cols = (rows - first + start_pos) % raw_cache.shape[1]
            live = token_key.index_select(0, rows.clamp_min(first).flatten())
            history = raw_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
            history = history.index_select(0, ring_cols.flatten())
            joined = torch.where((rows >= first).flatten()[:, None, None], live, history)
            pooled = joined.reshape(closes.numel(), ratio, 1, indexer.index_head_dim)
            pooled = pooled.float().mean(dim=1).to(token_key.dtype)
            first_rows = begin.flatten()
            first_axis = position_rows.index_select(0, first_rows.clamp_min(first))
            if first_close - ratio + 1 < first:
                if rope_cache is None:
                    group_start = raw.logical_positions.index_select(0, closes) - (ratio - 1)
                    old_axis = group_start[:, None]
                else:
                    rope_rows = rope_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
                    old_axis = rope_rows.index_select(0, ring_cols[:, 0].contiguous()).squeeze(1)
                first_axis = torch.where((first_rows >= first)[:, None], first_axis, old_axis)
            group_key = indexer.normalize_compressed_keys(pooled, first_axis)
            mapping = writes.get(("group", req)) if writes is not None else None
            if mapping is None:
                group_ids = raw.logical_positions.index_select(0, closes) // ratio
                group_pages = compressed.block_table[req, group_ids // group_page_size].long()
                mapping = _live_slots(group_pages * group_page_size + group_ids % group_page_size)
                if writes is not None:
                    writes["group", req] = mapping
            _write_slots(group_cache, mapping, group_key)
        retained = max(first, stop - raw_cache.shape[1])
        raw_mapping = writes.get(("ring", req)) if writes is not None else None
        if raw_mapping is None:
            raw_mapping = _live_slots(raw.slot_mapping[retained:stop].long())
            if writes is not None:
                writes["ring", req] = raw_mapping
        _write_slots(raw_cache, raw_mapping, token_key[retained:stop])
        if rope_cache is not None:
            _write_slots(rope_cache, raw_mapping, position_rows[retained:stop, None, :].contiguous())
    return query, group_cache


def _selected_tokens(q, cache, table, query_pos, ratio, budget, *, last_pos):
    visible = (query_pos + 1) // ratio
    group_count = (last_pos + 1) // ratio
    if group_count <= budget // ratio:
        columns = torch.arange(last_pos + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    groups = torch.arange(group_count, device=q.device)
    page_size = cache.shape[1]
    physical = table[groups // page_size].long()
    keys = cache[physical, groups % page_size, 0]
    scaled_query = q.reshape(-1, q.shape[-1]) * (1 / math.sqrt(q.shape[-1]))
    scores = (scaled_query @ keys.transpose(0, 1)).float()
    scores = scores.reshape(q.shape[0], q.shape[1], group_count).relu_().sum(dim=1)
    scores.masked_fill_(groups[None, :] >= visible[:, None], float("-inf"))
    count = budget // ratio
    _, best = scores.topk(count, dim=1, sorted=False)
    complete = best[..., None] * ratio + torch.arange(ratio, device=q.device)
    complete = complete.flatten(1)
    tail = visible[:, None] * ratio + torch.arange(ratio - 1, device=q.device)
    tokens = torch.cat((complete, tail), dim=1)
    valid_complete = (best < visible[:, None]).repeat_interleave(ratio, dim=1)
    valid_tail = tail <= query_pos[:, None]
    return tokens, torch.cat((valid_complete, valid_tail), dim=1)


def sparse_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, main, raw, compressed, scale, budget,
    *, prefill=None,
):
    """Update the raw and compressed caches, then score each causal sparse row."""
    tokens = raw.num_actual_tokens
    step = getattr(main, "qsa_310_step", None)
    spans = step.spans if step is not None and indexer.raw_key_cache.prefix in step.targets else None
    scheduled = bool(spans and spans[-1][1] == tokens and len(spans) + 1 == raw.query_start_loc.numel())
    if scheduled:
        writes = step.writes(main, raw, compressed, indexer)
    else:
        writes = None
        logical = raw.logical_positions[:tokens].cpu().tolist()
        starts = raw.query_start_loc.cpu().tolist()
        spans = tuple((a, b, logical) for a, b in zip(starts, starts[1:]))
    index_query, group_cache = _update_indexer(
        indexer, hidden[:tokens], positions[..., :tokens], raw, compressed, spans, writes
    )
    cache_k, cache_v = cache
    slots = writes.get("main") if writes is not None else None
    if slots is None:
        slots = _live_slots(main.slot_mapping[:tokens].long())
        if writes is not None:
            writes["main"] = slots
    _write_slots(cache_k, slots, key[:tokens])
    _write_slots(cache_v, slots, value[:tokens])
    page_size = cache_k.shape[1]
    ratio = indexer.compress_ratio
    output.zero_()
    replay_width = budget + ratio - 1 if STABLE_BATCH else 0
    for req, (first, stop, logical) in enumerate(spans):
        last_dense = min(stop, first + max(0, budget - logical[first])) if first < stop else first
        if first < last_dense:
            from .qsa import _dense_request

            _dense_request(
                query, output, cache_k, cache_v, main.block_table[req], page_size, logical, first, last_dense, scale,
                replay_width=replay_width, device_positions=raw.logical_positions if scheduled else None,
            )
        if prefill is not None and stop - last_dense >= _SPARSE_ROWS_PER_TILE and prefill(
            query, output, cache, main.block_table[req], index_query, group_cache, compressed.block_table[req],
            raw.logical_positions, logical, last_dense, stop, ratio, budget, scale,
        ):
            continue
        for start in range(last_dense, stop, _SPARSE_ROWS_PER_TILE):
            end = min(start + _SPARSE_ROWS_PER_TILE, stop)
            query_positions = raw.logical_positions[start:end].long()
            indices, valid = _selected_tokens(
                index_query[start:end],
                group_cache,
                compressed.block_table[req],
                query_positions,
                ratio,
                budget,
                last_pos=logical[end - 1],
            )
            safe = torch.minimum(indices, query_positions[:, None])
            pages = main.block_table[req, safe // page_size].long()
            offsets = safe % page_size
            q_rows, width = safe.shape
            cache_shape = (q_rows, width, cache_k.shape[2], cache_k.shape[3])
            keys = cache_k[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            values = cache_v[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            rows, kv_heads, width, dim = keys.shape
            q = query[start:end].reshape(rows * kv_heads, -1, dim)
            logits = torch.bmm(q * scale, keys.reshape(-1, width, dim).transpose(1, 2)).float()
            logits = logits.reshape(rows, kv_heads, -1, width)
            logits.masked_fill_(~valid[:, None, None, :], float("-inf"))
            probs = _attention_softmax(logits, replay_width).to(values.dtype).flatten(0, 1)
            result = torch.bmm(probs, values.reshape(-1, width, dim))
            output[start:end].copy_(result.reshape_as(output[start:end]))


def refresh_rows(dest, columns, table, page_size, last, *, layouts=None):
    """Refresh a captured gather buffer without touching unallocated future pages."""
    if layouts is not None:
        # Only cache the logical layout. The allocator may replace every
        # physical page (or shorten the live table) between replays.
        length = columns.numel()
        key = (columns.device, length, page_size)
        if key not in layouts:
            count = (length + page_size - 1) // page_size
            logical = torch.arange(count, dtype=torch.long, device=columns.device)
            grid = torch.arange(count * page_size, dtype=torch.long, device=columns.device).view(count, page_size)
            layouts[key] = logical, grid, logical[:, None].expand_as(grid).reshape(-1)
        logical, grid, page_of = layouts[key]
        # Clamp the page and the position independently. Every padded row
        # must point to the last live slot, including on a partial page.
        last = last.clamp(0, length - 1)
        pages = torch.minimum(logical, page_of.index_select(0, last))
        bias = (table.index_select(0, pages).long() - pages) * page_size
        rows = torch.minimum(grid, last) + bias[:, None]
        dest.copy_(rows.flatten()[:length])
        return

    live = torch.minimum(columns, last)
    pages = table.index_select(0, live // page_size).long()
    dest.copy_(pages * page_size + live % page_size)


def graph_sparse_paged_qsa(indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget):
    """Replay one decode row or a single MTP verification on arbitrary physical pages."""
    pos, raw_page, main_slot, kv_rows, group_rows = inputs
    width = query.shape[0]
    if not all(t.is_contiguous() for t in cache):
        raise ValueError("Graph replay requires separate contiguous K and V pages")
    if not 1 <= width <= MAX_VERIFY_WIDTH or pos.numel() != width or main_slot.numel() != width:
        raise ValueError("Expected one unpadded decode or verification request")
    # Keep the unfinished group intact even if all drafts are rejected.
    ring_width = _page_major_index_cache(indexer.raw_key_cache.key_cache).shape[1]
    if indexer.compress_ratio != 4 or ring_width < indexer.compress_ratio + width - 1:
        raise ValueError("QSA replay needs four raw slots plus one per draft")
    index_query, token_key = indexer.project_qk(hidden, positions)
    if width > 1 and _BATCH_VERIFY:
        # A tile closes at most one compressed group. Earlier tiles must
        # publish their raw keys and KV rows before the next tile reads them.
        for start in range(0, width, indexer.compress_ratio):
            tile = slice(start, start + indexer.compress_ratio)
            _graph_verify(indexer, index_query[tile], token_key[tile], positions[..., tile],
                          query[tile], key[tile], value[tile], cache, output[tile],
                          pos[tile], raw_page, main_slot[tile], kv_rows, group_rows, scale, budget)
        return
    # Write and score in causal order. After rejection the next call rewrites the
    # same position (including a possible group close) before it can be selected.
    for i in range(width):
        row = slice(i, i + 1)
        _graph_row(indexer, index_query[row], token_key[row], positions[..., row],
                   query[row], key[row], value[row], cache, output[row], pos[row],
                   raw_page, main_slot[row], kv_rows, group_rows, scale, budget)


def _ordered_mask(valid, pos, visible, topk):
    # When all groups fit, best already enumerates consecutive groups.
    # Put the partial group immediately after its predecessors, as in dense
    # attention. Leaving masked gaps before it changes FP16 accumulation.
    if not STABLE_BATCH or REPLAY_BATCH:
        return valid
    columns = torch.arange(valid.shape[-1], device=valid.device)
    return torch.where(visible <= topk, columns <= pos, valid)


def _group_write_slot(indexer, main_slot, group_rows, group):
    if getattr(getattr(indexer.raw_key_cache, "cache_config", None), "enable_prefix_caching", False):
        # Reads clamp to the last completed group. At a cache hit that can
        # still lie in the read-only prefix. The main and compressed caches
        # share physical page IDs, so write only to the new token's page.
        return main_slot[:1] // indexer.compress_ratio
    return group_rows.index_select(0, group)


def _graph_row(indexer, index_query, token_key, positions, query, key, value, cache, output,
               pos, raw_page, main_slot, kv_rows, group_rows, scale, budget):
    ratio = indexer.compress_ratio
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    ring_width = raw.shape[1]
    raw = raw.flatten(0, 1)
    groups = groups.flatten(0, 1)
    group_start = pos - (ratio - 1)
    history_slots = raw_page * ring_width + (group_start + torch.arange(ratio - 1, device=pos.device)) % ring_width
    history = raw.index_select(0, history_slots)
    pooled = torch.cat((history, token_key), dim=0).float().mean(0, keepdim=True).to(token_key.dtype)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    position_row = positions.reshape(1, 1).expand(1, 3) if positions.ndim == 1 else positions.T
    completed = ((pos + 1) % ratio == 0).view(1, 1, 1)
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_cache = _page_major_index_cache(rope_cache).flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:1]).squeeze(1)
        # A fresh private ring can contain arbitrary bits after a prefix
        # hit. Even a discarded key would use its anchor as a RoPE index.
        anchor = torch.where(completed.view(1, 1), anchor, position_row.to(anchor.dtype))
    compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    group_slot = _group_write_slot(indexer, main_slot, group_rows, pos // ratio)
    groups.index_copy_(0, group_slot, torch.where(completed, compressed_key, groups.index_select(0, group_slot)))
    raw_slot = raw_page * ring_width + pos % ring_width
    raw.index_copy_(0, raw_slot, token_key)
    if rope_cache is not None:
        rope_cache.index_copy_(0, raw_slot, position_row[:, None, :].to(rope_cache.dtype))

    cols = torch.arange(group_rows.numel(), device=pos.device)
    group_keys = groups.index_select(0, group_rows).squeeze(1)
    scaled_index = index_query.flatten(0, 1) * (1 / math.sqrt(index_query.shape[-1]))
    scores = (scaled_index @ group_keys.T).float().relu().sum(dim=0)
    visible = (pos + 1) // ratio
    scores.masked_fill_(cols >= visible, float("-inf"))
    topk = budget // ratio
    best = scores.topk(topk, sorted=False).indices
    best = torch.where(visible <= topk, cols[:topk], best)
    offsets = torch.arange(ratio, device=pos.device)
    complete = (best[:, None] * ratio + offsets).flatten()
    tail = visible * ratio + offsets[: ratio - 1]
    selected = torch.cat((complete, tail))
    valid = torch.cat(((best[:, None] < visible).expand(-1, ratio).flatten(), tail <= pos))
    valid = _ordered_mask(valid, pos, visible, topk)
    slots = kv_rows.index_select(0, torch.minimum(selected, pos))
    from .qsa import graph_paged_qsa

    graph_paged_qsa(query, key, value, cache, output, (main_slot, slots[None], valid[None]), scale)


def _graph_verify(indexer, index_query, token_key, positions, query, key, value, cache, output,
                 pos, raw_page, main_slot, kv_rows, group_rows, scale, budget):
    """At most four contiguous verification rows with per-row causal visibility."""
    from .qsa import graph_paged_qsa

    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    ring = raw.shape[1]
    raw = raw.flatten(0, 1)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache).flatten(0, 1)
    lanes = torch.arange(4, device=pos.device)
    # The ring guard keeps the preceding three keys and all new rows
    # disjoint. Rejected rows are overwritten before they become visible.
    raw_slots = raw_page * ring + pos % ring
    raw.index_copy_(0, raw_slots, token_key)
    group = pos[:1] // 4
    start = group * 4
    history = raw_page * ring + (start + lanes) % ring
    rope = indexer.raw_key_cache.rope_position_cache
    if rope is None:
        anchor = start[:, None]
    else:
        rope = _page_major_index_cache(rope).flatten(0, 1)
        coords = positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T
        rope.index_copy_(0, raw_slots, coords[:, None, :].to(rope.dtype))
        anchor = rope.index_select(0, history[:1]).squeeze(1)
    pooled = raw.index_select(0, history).float().mean(0, keepdim=True).to(token_key.dtype)
    compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    closes = (start + 3 <= pos[-1:]).view(1, 1, 1)
    slot = _group_write_slot(indexer, main_slot, group_rows, group)
    groups.index_copy_(0, slot, torch.where(closes, compressed_key, groups.index_select(0, slot)))

    # Read compressed keys once. A group closed by a later draft stays
    # masked for earlier rows, including when the following page is absent.
    cols = torch.arange(group_rows.numel(), device=pos.device)
    group_keys = groups.index_select(0, group_rows).squeeze(1)
    scaled = index_query.flatten(0, 1) * (1 / math.sqrt(index_query.shape[-1]))
    scores = (scaled @ group_keys.T).float().relu().view(query.shape[0], index_query.shape[1], -1).sum(1)
    visible = (pos[:, None] + 1) // 4
    scores.masked_fill_(cols >= visible, float("-inf"))
    topk = budget // 4
    best = scores.topk(topk, dim=-1, sorted=False).indices
    best = torch.where(visible <= topk, cols[:topk], best)
    complete = (best[:, :, None] * 4 + lanes).flatten(1)
    tail = visible * 4 + lanes[:3]
    selected = torch.cat((complete, tail), dim=1)
    valid = torch.cat(((best < visible)[:, :, None].expand(-1, -1, 4).flatten(1), tail <= pos[:, None]), dim=1)
    valid = _ordered_mask(valid, pos[:, None], visible, topk)
    slots = kv_rows.index_select(0, torch.minimum(selected, pos[:, None]).flatten()).view_as(selected)
    graph_paged_qsa(query, key, value, cache, output, (main_slot, slots, valid), scale)
