# SPDX-License-Identifier: Apache-2.0
"""One immutable routing decision shared by model imports, cache allocation and MTP."""
import os

TP = int(os.getenv("QWEN4_TP", "2"))
PATH = os.getenv("QWEN4_PATH", "tp2" if TP == 2 else "generic")
if TP < 2 or PATH not in ("tp2", "generic") or (PATH == "tp2" and TP != 2):
    raise ValueError("Invalid 310P Qwen4 execution path")
OPTIMIZED = PATH == "tp2"
HYBRID = OPTIMIZED and os.getenv("VLLM_310P_HYBRID") == "1"
# 专用路径的长度含一个采样预留槽。块总数还包含空页、原始索引环和递归状态。
TP2_LENGTH_BLOCKS = {262145: 240, 393217: 354}
TP2_PAGE_SIZE = 1152
_BATCH_MODE = os.getenv("QWEN4_BATCH_MODE", "native")
STABLE_BATCH = not OPTIMIZED and _BATCH_MODE in ("stable", "replay")
REPLAY_BATCH = not OPTIMIZED and _BATCH_MODE == "replay"
FUSED_GDN_TAIL = STABLE_BATCH and os.getenv("QWEN4_GDN_TAIL") == "1"
DEVICE_QSA_METADATA = not OPTIMIZED and os.getenv("QWEN4_QSA_METADATA") == "device"
# recurrent_gated_delta_rule_v310.h reserves MAX_MTP rows, including the target.
MAX_VERIFY_WIDTH = 8


def batch_splits(field):
    """Read the scheduler's mixed-batch plan, scoped to the current forward."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available():
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            for layer in metadata.values():
                if hasattr(layer, field):
                    return getattr(layer, field)
    return ()


def moe_splits(lengths, prefill_lengths, is_prefilling, *, expert_parallel=False):
    """Preserve the single-request W8A8 kernel choice before sorting by expert."""
    # A long prompt can start in the unused tail of a previous chunk. For
    # example, 960+64 scheduled rows can both belong to 4K+ prompts. Keep
    # those rows together, but still isolate a real 64-token prompt or decode.
    groups = []
    previous_long = False
    for length, total, prefill in zip(lengths, prefill_lengths, is_prefilling, strict=True):
        size = int(length)
        if size <= 0:
            return ()
        long_prefill = bool(prefill) and int(total) >= 128
        if previous_long and long_prefill:
            groups[-1] += size
        else:
            groups.append(size)
        previous_long = long_prefill

    parts = []
    for size in groups:
        # With TP-sharded experts, top-8 expands 1..8, 9..127 and 128+
        # tokens into distinct W8A8 projection ranges. Whole experts have
        # another transition inside the middle range (e.g. 52+52).
        # Keep these short EP prefills separate rather than relying on
        # one projection threshold for every expert partition.
        if parts and (parts[-1] + size <= 8
                      or (not expert_parallel and 8 < parts[-1] and 8 < size and parts[-1] + size < 128)
                      or (parts[-1] >= 128 and size >= 128)):
            parts[-1] += size
        else:
            parts.append(size)
    return tuple(parts) if len(parts) > 1 else ()
