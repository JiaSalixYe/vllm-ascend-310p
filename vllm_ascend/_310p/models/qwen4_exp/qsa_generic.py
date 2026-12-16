# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged QSA prefill for independent requests with arbitrary physical page order."""

import math
from functools import partial

import torch

from . import flat_kv, qsa_fallback

_SCORE_ROWS = 32
_READ_ROWS = 4


def _select(q, keys, positions, logical, columns, lanes, budget):
    """Score up to 32 rows together, retaining the reference TopK widths for ties."""
    ratio = lanes.numel()
    visible = (positions + 1) // ratio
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
    complete = (torch.cat(best)[..., None] * ratio + lanes).flatten(1)
    boundary = visible[:, None] * ratio
    tail = boundary + lanes[:-1]
    valid = torch.cat((complete < boundary, tail <= positions[:, None]), dim=1)
    return torch.cat((complete, tail), dim=1), valid


def _prefill(query, output, cache, table, index_query, groups, group_table, positions, logical,
             first, stop, ratio, budget, scale):
    # Keep decode, short tails and unfamiliar layouts on the reference path.
    if stop - first < qsa_fallback._SPARSE_ROWS_PER_TILE or ratio != 4 or budget % ratio:
        return False
    if logical[first:stop] != list(range(logical[first], logical[first] + stop - first)):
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
    count = length // ratio
    page = groups.shape[1]
    group_pages = group_table[:(count + page - 1) // page].long()
    keys = groups.index_select(0, group_pages)[:, :, 0].flatten(0, 1)[:count]
    columns = torch.arange(count, device=query.device)
    lanes = torch.arange(ratio, device=query.device)
    heads, dim = k.shape[1:]

    for start in range(first, stop, _SCORE_ROWS):
        end = min(start + _SCORE_ROWS, stop)
        pos = positions[start:end].long()
        ids, valid = _select(index_query[start:end], keys, pos, logical[start:end], columns, lanes, budget)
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
