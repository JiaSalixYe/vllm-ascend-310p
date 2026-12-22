# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token-to-request mapping on 310P, where Triton is unavailable."""

from contextvars import ContextVar
from functools import wraps

import torch
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.v1.attention.ops import metadata

from vllm_ascend.device.device_config import is_310p

from .execution import DEVICE_QSA_METADATA

_building_qsa = ContextVar("qwen4_310p_building_qsa_metadata", default=False)
_original_mapping = metadata.compute_token_to_req_indices
_original_build = qsa_indexer.build_qsa_metadata


def _device_mapping(query_start_loc, out, num_mapped_tokens, num_tokens):
    """Rightmost request start <= token. Empty requests may repeat a start."""
    count = query_start_loc.numel() - 1
    mapped = out[:num_tokens]
    if not 0 <= num_mapped_tokens <= num_tokens <= out.numel() or (count < 1 and num_mapped_tokens):
        raise ValueError("Invalid QSA request mapping shape")
    if count <= 1 or num_mapped_tokens == 0:
        return mapped.zero_()
    if query_start_loc.device != out.device:
        raise ValueError("QSA offsets and request indices must share a device")
    columns = torch.arange(num_mapped_tokens, device=out.device, dtype=query_start_loc.dtype)
    if count <= 8:
        # Small batches need at most seven comparisons per token.
        ids = (columns[:, None] >= query_start_loc[None, 1:-1]).sum(1, dtype=out.dtype)
    else:
        # Bound scratch memory independently of the request count. The last
        # endpoint is a sentinel. Search only real starts, never padded rows.
        ids = torch.zeros_like(columns)
        for bit in reversed(range((count - 1).bit_length())):
            candidate = (ids + (1 << bit)).clamp_max(count - 1)
            start = query_start_loc.index_select(0, candidate.long())
            ids = torch.where(columns >= start, candidate, ids)
    mapped[:num_mapped_tokens].copy_(ids)
    mapped[num_mapped_tokens:].zero_()
    return mapped


def _compute_token_to_req_indices(query_start_loc, out, num_mapped_tokens, num_tokens):
    if not _building_qsa.get():
        return _original_mapping(query_start_loc, out, num_mapped_tokens, num_tokens)
    if DEVICE_QSA_METADATA:
        return _device_mapping(query_start_loc, out, num_mapped_tokens, num_tokens)
    ends = query_start_loc[1:].cpu()
    tokens = torch.arange(num_mapped_tokens, dtype=ends.dtype)
    out[:num_mapped_tokens].copy_(torch.searchsorted(ends, tokens, right=True))
    out[num_mapped_tokens:num_tokens].zero_()
    return out[:num_tokens]


@wraps(_original_build)
def _build_qsa_metadata(*args, **kwargs):
    token = _building_qsa.set(True)
    try:
        return _original_build(*args, **kwargs)
    finally:
        _building_qsa.reset(token)


if is_310p():
    metadata.compute_token_to_req_indices = _compute_token_to_req_indices
    qsa_indexer.build_qsa_metadata = _build_qsa_metadata
