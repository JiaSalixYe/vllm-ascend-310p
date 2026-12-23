# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged QSA prefill for independent requests with arbitrary physical page order."""

import math
import os
from functools import partial

import torch

from . import flat_kv, qsa_fallback

_SCORE_ROWS = 32
_READ_ROWS = 4
_MODE = os.environ.get("QWEN4_QSA", "auto")
_SHARE = _MODE in ("auto", "pipe")
# Limit the size of both the score matrix and the group-ID exchange.
_BATCH_ROWS = 128
_MAX_BATCH_COLS = 16384
_MIN_SHARED_ROWS = 256
_MAX_SHARED_ROWS = 4096


def _expand(best, visible, positions, lanes):
    ratio = lanes.numel()
    complete = (best[..., None] * ratio + lanes).flatten(1)
    boundary = visible[:, None] * ratio
    tail = boundary + lanes[:-1]
    valid = torch.cat((complete < boundary, tail <= positions[:, None]), dim=1)
    return torch.cat((complete, tail), dim=1), valid


def _local_groups(q, keys, visible, logical, columns, ratio, budget):
    """Batch the score matmul but preserve FP32 conversion and exact TopK widths."""
    width = (logical[-1] + 1) // ratio
    scaled = q.flatten(0, 1) * (1 / math.sqrt(q.shape[-1]))
    scores = (scaled @ keys[:width].T).float().view(len(logical), q.shape[1], width).relu_().sum(1)
    scores.masked_fill_(columns[None, :width] >= visible[:, None], -math.inf)

    # Even masked future columns can change the order of equal scores in topk.
    # Each original tile must see exactly its old number of columns.
    best = []
    step = qsa_fallback._SPARSE_ROWS_PER_TILE
    for i in range(0, len(logical), step):
        end = min(i + step, len(logical))
        n = (logical[end - 1] + 1) // ratio
        tile = scores[i:end, :n].contiguous()
        best.append(tile.topk(budget // ratio, dim=1, sorted=False).indices)
    return torch.cat(best)


def _select(q, keys, positions, logical, columns, lanes, budget):
    ratio = lanes.numel()
    visible = (positions + 1) // ratio
    best = _local_groups(q, keys, visible, logical, columns, ratio, budget)
    return _expand(best, visible, positions, lanes)


def _shared_prefix(rows, world):
    # Keep whole 32-row tiles on the same rank. Any suffix is computed locally.
    unit = world * _SCORE_ROWS
    return rows // unit * unit if world > 1 and rows >= max(_MIN_SHARED_ROWS, unit) else 0


def _share(q, keys, visible, logical, columns, group):
    """The replicated indexer has the same inputs on all ranks. Only exchange IDs."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    n = _shared_prefix(len(logical), world)
    if not n:
        return None
    rank = dist.get_rank(group)
    rows = n // world
    first = rank * rows
    stop = first + rows
    parts = []
    # Wider histories still share the work but retain the original tile shape
    # and tie handling. Bound score storage independently of context length.
    batched = (logical[n - 1] + 1) // 4 <= _MAX_BATCH_COLS
    step = _BATCH_ROWS if batched else _SCORE_ROWS
    for i in range(first, stop, step):
        j = min(i + step, stop)
        best = _local_groups(q[i:j], keys, visible[i:j], logical[i:j], columns, 4, 2048)
        parts.append(best.int())
    local = torch.cat(parts)
    shared = local.new_empty((n, 512))
    dist.all_gather_into_tensor(shared, local, group=group)
    return shared


def _tp_group(index_query, budget, rows):
    if (_SHARE and index_query.device.type == "npu" and index_query.dtype == torch.float16
            and budget == 2048 and rows >= _MIN_SHARED_ROWS):
        from vllm.distributed import get_tp_group
        return get_tp_group().device_group
    return None


def _tiles(index_query, keys, positions, logical, columns, lanes, budget, first, stop):
    """All ranks use the same request boundaries, including in mixed batches."""
    group = _tp_group(index_query, budget, stop - first)

    for base in range(first, stop, _MAX_SHARED_ROWS):
        limit = min(base + _MAX_SHARED_ROWS, stop)
        start = base
        if group is not None:
            pos = positions[base:limit].long()
            visible = (pos + 1) // 4
            shared = _share(index_query[base:limit], keys, visible, logical[base:limit], columns, group)
            if shared is not None:
                start += shared.shape[0]
                for i in range(0, shared.shape[0], _BATCH_ROWS):
                    j = min(i + _BATCH_ROWS, shared.shape[0])
                    ids, valid = _expand(shared[i:j].long(), visible[i:j], pos[i:j], lanes)
                    yield base + i, base + j, pos[i:j], ids, valid
        for i in range(start, limit, _SCORE_ROWS):
            j = min(i + _SCORE_ROWS, limit)
            pos = positions[i:j].long()
            ids, valid = _select(index_query[i:j], keys, pos, logical[i:j], columns, lanes, budget)
            yield i, j, pos, ids, valid


def _pipe_layout(query, output, k, v, rows, length, budget):
    # The installed kernel consumes 32 rows, eight query heads and one KV
    # head with 256 channels. Never narrow a history to make it eligible.
    return (budget == 2048 and 128 <= rows <= length - budget and rows % 32 == 0
            and length <= 65536 and length % 32 == 0
            and query.ndim == 3 and query.shape[1] in (1, 2, 4, 8) and query.shape[2] == 256
            and k.shape == v.shape and k.shape[1:] == (1, 256)
            and output.shape[0] == query.shape[0] and output.numel() == query.numel()
            and query.dtype == output.dtype == k.dtype == v.dtype == torch.float16
            and query.device == output.device == k.device == v.device)


def _pack_live_kv(k, v, slots, length):
    """Gather only this request's live pages, without assuming page IDs are contiguous."""
    from .prefill import pack_pages

    return tuple(pack_pages(x.index_select(0, slots[:length]), length) for x in (k, v))


def _pipe_rows(query, output, packed, positions, ids, valid, scale):
    """Feed fixed 32-row tiles to the existing 8-head kernel. Pad independent heads only."""
    from . import prefill

    keys, values = packed
    heads = query.shape[1]
    for start in range(0, len(query), 32):
        tile = slice(start, start + 32)
        q = query[tile]
        # The raw group is masked when a row completes its fourth token.
        # Always address the current group, even if the next group is absent.
        # TopK indices are bounded by the number of complete live groups.
        # Bound even a masked tail before passing raw addresses to AscendC.
        chosen = (ids[tile, :2048:4] // 4).clamp(0, len(keys) - 1).int()
        tail = (positions[tile] // 4).clamp(0, len(keys) - 1).int()
        groups = prefill.group_table(chosen, tail)
        if heads < 8:
            q = torch.nn.functional.pad(q, (0, 0, 0, 8 - heads))
        q = (q.reshape(256, 256) * scale).contiguous()
        scores = prefill.sparse_qk(q, keys, groups)[:, :, :2051].contiguous().float()
        scores.masked_fill_(~valid[tile, None, :], -math.inf)
        probs = scores.softmax(dim=-1).to(q.dtype)
        padded = torch.nn.functional.pad(probs, (0, 13)).contiguous()
        result = q.new_empty(32, 8, 256)
        prefill.apply_pv("pipe53", padded, values, groups, result)
        output[tile].copy_(result[:, :heads].reshape_as(output[tile]))


def _prefill(query, output, cache, table, index_query, groups, group_table, positions, logical,
             first, stop, ratio, budget, scale, *, pipe=False):
    # Keep decode, short tails and unfamiliar layouts on the reference path.
    if stop - first < qsa_fallback._SPARSE_ROWS_PER_TILE or ratio != 4 or budget % ratio:
        return False
    expected = range(logical[first], logical[first] + stop - first)
    if logical[first:stop] != (expected if isinstance(logical, range) else list(expected)):
        return False
    try:
        k, pitch = flat_kv.flat(cache[0])
        v, v_pitch = flat_kv.flat(cache[1])
    except ValueError:
        return False
    if pitch != v_pitch or cache[0].shape != cache[1].shape:
        return False

    # These tensors belong to just this request, layer and scheduler step.
    # Map logical positions using the true page pitch, including interleaved K/V.
    length = logical[stop - 1] + 1
    page = cache[0].shape[1]
    pages = table[:(length + page - 1) // page].long()
    slots = (pages[:, None] * pitch + torch.arange(page, device=query.device)).flatten()
    packed = None
    if (pipe and query.device.type == "npu" and _pipe_layout(query, output, k, v, stop - first, length, budget)
            and not torch.npu.is_current_stream_capturing()):
        packed = _pack_live_kv(k, v, slots, length)
    count = length // ratio
    page = groups.shape[1]
    group_pages = group_table[:(count + page - 1) // page].long()
    keys = groups.index_select(0, group_pages)[:, :, 0].flatten(0, 1)[:count]
    columns = torch.arange(count, device=query.device)
    lanes = torch.arange(ratio, device=query.device)
    heads, dim = k.shape[1:]

    for start, end, pos, ids, valid in _tiles(
        index_query, keys, positions, logical, columns, lanes, budget, first, stop
    ):
        if packed is not None:
            # All selected tiles are multiples of 32, including any rank-local suffix.
            _pipe_rows(query[start:end], output[start:end], packed, pos, ids, valid, scale)
            continue
        offsets = slots.index_select(0, torch.minimum(ids, pos[:, None]).flatten()).view_as(ids)
        # Bound temporary KV memory independently of scoring width and TP degree.
        for i in range(start, end, _READ_ROWS):
            j = min(i + _READ_ROWS, end)
            part = slice(i - start, j - start)
            rows, width = offsets[part].shape
            indices = offsets[part].flatten()
            shape = (rows, width, heads, dim)
            kk, vv = (x.index_select(0, indices).view(shape).transpose(1, 2) for x in (k, v))
            q = query[i:j].reshape(rows * heads, -1, dim)
            logits = torch.bmm(q * scale, kk.reshape(-1, width, dim).transpose(1, 2)).float()
            logits = logits.view(rows, heads, -1, width)
            logits.masked_fill_(~valid[part, None, None, :], -math.inf)
            probs = logits.softmax(dim=-1).to(v.dtype).flatten(0, 1)
            result = torch.bmm(probs, vv.reshape(-1, width, dim))
            output[i:j].copy_(result.reshape_as(output[i:j]))
    return True


sparse_paged_qsa = partial(qsa_fallback.sparse_paged_qsa, prefill=_prefill)
# Draft attention retains the generic reader. Both paths share the original
# selector, causal mask and TP collectives, including partial-rank tails.
target_paged_qsa = sparse_paged_qsa
if _MODE == "pipe":
    target_paged_qsa = partial(qsa_fallback.sparse_paged_qsa, prefill=partial(_prefill, pipe=True))
