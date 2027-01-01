# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Replay long QSA in causal order with the original single-row math."""


def verify(one, indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget):
    pos, raw_page, slot, kv_rows, group_rows, group_meta, table, mask, last = inputs[:9]
    width = query.shape[0]
    if width not in (1, 2) or pos.numel() != width or slot.numel() != width:
        raise ValueError("expected one live request, one or two rows")
    if indexer.compress_ratio != 4:
        raise ValueError("expected groups of four")
    # The second write may be rejected. Replaying that position rewrites KV
    # and the closing group before scoring. The previous three raw keys must
    # survive the speculative write, including across a ring wrap.
    raw = indexer.raw_key_cache.key_cache
    if max(raw.shape[1:3]) < 4:
        raise ValueError("insufficient raw key history")
    paired_q, paired_k = indexer.project_qk(hidden, positions)
    from .pair_scores import choose
    from .qsa import graph_paged_qsa
    from .contiguous_kv import slots as select, direct_scores
    import torch
    # A close in row 1 changes only a column outside row 0's visible
    # prefix. The raw ring is consumed in order. Main K/V writes stay
    # interleaved with attention so row 0 cannot read row 1.
    for i in range(width):
        row=slice(i,i+1)
        groups=one(indexer,paired_k[row],positions[...,row],pos[row],
                   raw_page,group_rows,group_meta[i,:1])
    if len(inputs) == 11:
        # 十层共用同一批次的槽和掩码。两个 KV 写入仍与各自的注意力交错。
        for i in range(width):
            row = slice(i, i + 1)
            graph_paged_qsa(query[row], key[row], value[row], cache, output[row],
                            (slot[row], inputs[9][row], inputs[10][row]), scale)
        return
    lanes = torch.arange(4,device=pos.device)
    if len(inputs) == 10 and inputs[9].numel() == budget // 4:
        # 短图中两行可见组都不超过预算。原 choose 在此条件下也只返回顺序组号。
        # 必须保留上面的索引写入，以便下一步越过短图边界后可立即检索。
        best = (inputs[9],) * width
    else:
        columns = inputs[9] if len(inputs) == 10 else group_rows
        values = direct_scores(paired_q, groups, columns)
        if columns.numel() < group_rows.numel():
            # 保留原宽度和逐行 topk。改变输入长度可能改变并列分数的选组及次序。
            values = torch.nn.functional.pad(values, (0, group_rows.numel() - columns.numel()),
                                              value=float("-inf"))
        best = choose(values, group_meta[:width, 1], budget)
    for i in range(width):
        row=slice(i,i+1)
        slots,valid=select(best[i],group_meta[i,1:2],pos[row],lanes)
        graph_paged_qsa(query[row],key[row],value[row],cache,output[row],
                        (slot[row],slots[None],valid[None]),scale)
