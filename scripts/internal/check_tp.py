# SPDX-License-Identifier: Apache-2.0
"""Exercise CPU/Gloo collectives for QSA, PLE, MoE and greedy draft selection."""
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["GLOO_SOCKET_IFNAME"] = "lo"

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from check_cpu import argmax_fixture, helpers
from qwen4_exp import qsa_fallback, qsa_generic


def check_groups(group, start, count, values):
    # The last rank sees the highest visible column. Check exact ID order even
    # when every score is tied and when only part of a request can be split.
    positions = torch.arange(start, start + count)
    visible = (positions + 1) // 4
    columns = torch.arange(int(visible[-1]))
    keys = torch.zeros(len(columns), 128, dtype=torch.float16)
    keys[:, 0] = columns
    q = torch.zeros(len(positions), 4, 128, dtype=torch.float16)
    # Each rank needs a complete 32-row tile. TP16 must leave a
    # 256-row chunk local, even though smaller groups can share it.
    tile = 32 * dist.get_world_size(group)
    shared = count // tile * tile if count >= 256 else 0
    for value in values:
        q[:, :, 0] = value
        ids = qsa_generic._share(q, keys, visible, positions.tolist(), columns, group)
        if not shared:
            assert ids is None
            continue
        assert ids.shape == (shared, 512) and ids.dtype == torch.int32
        for i in range(0, len(ids), 8):
            width = int(visible[i + 7])
            scores = columns[:width].float().expand(8, -1) * value
            scores.masked_fill_(columns[None, :width] >= visible[i:i+8, None], -torch.inf)
            expected = scores.topk(512, dim=1, sorted=False).indices
            torch.testing.assert_close(ids[i:i+8].long(), expected, atol=0, rtol=0)


def check_packed(group, rank, world):
    # Replicate the index projections but give each rank different physical
    # page IDs and local query heads. Include partial groups and a decode row.
    dim = 8
    lengths = [265, 1, 519]
    bases = (2197, 2511, 2903)
    # Page lengths resolved after loading all layers of the pinned model.
    page = {2: 1152, 4: 640, 8: 384, 16: 256}[world]
    columns = max((base + size + page - 1) // page for base, size in zip(bases, lengths))
    blocks = len(lengths) * columns
    pos = torch.cat([torch.arange(start, start + n) for start, n in zip(bases, lengths)])
    starts = torch.tensor([0, *lengths]).cumsum(0)
    owners = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
    n = len(pos)
    torch.manual_seed(310)
    iq = torch.randint(-2, 3, (n, 4, dim)).half()
    hidden = torch.randint(-2, 3, (n, 1, dim)).half()
    grouped = torch.randint(-2, 3, (blocks, page // 4, 1, dim)).half()
    ring = torch.randn(3, 4, 1, dim).half()
    # Each of two global KV heads is replicated over half the ranks.
    torch.manual_seed(400 + rank // (world // 2))
    initial = torch.randn(blocks, 2, page, 1, dim).half()
    k, v = torch.randn(2, n, 1, dim).half()
    torch.manual_seed(500 + rank)
    q = torch.randn(n, 16 // world, dim).half()
    pages, groups = torch.randperm(blocks), torch.randperm(blocks)
    raw = NS(num_actual_tokens=n, logical_positions=pos, query_start_loc=starts,
             block_table=torch.arange(3)[:, None], slot_mapping=owners * 4 + pos % 4)
    table = pages.view(len(lengths), columns)
    main = NS(block_table=table, slot_mapping=table[owners, pos // page] * page + pos % page)

    def run(module):
        cache, history = torch.empty_like(initial), torch.empty_like(grouped)
        cache[pages], history[groups] = initial, grouped
        indexer = NS(compress_ratio=4, index_head_dim=dim, project_qk=lambda h, p: (iq, h),
                     normalize_compressed_keys=lambda x, p: x,
                     raw_key_cache=NS(key_cache=ring.clone(), rope_position_cache=None, prefix="target.raw"),
                     compressed_key_cache=NS(kv_cache=history))
        out = torch.full_like(q, float("nan"))
        module.sparse_paged_qsa(indexer, hidden, pos, q, k, v, cache.unbind(1), out,
                                main, raw, NS(block_table=groups.view_as(table)), dim**-0.5, 2048)
        return out, cache, history, indexer.raw_key_cache.key_cache

    reference = run(qsa_fallback)
    batch = NS(num_reqs=3, num_reqs_after_padding=3, num_tokens=n, num_tokens_after_padding=n,
               query_start_loc_np=starts.numpy(), num_scheduled_tokens=lengths, num_computed_tokens_np=bases,
               seq_lens_np=np.add(bases, lengths), pcp=None)
    for planned in (False, True):
        if planned:
            layer = NS(layer_name="target", indexer=NS(raw_key_cache=NS(prefix="target.raw")))
            qsa_fallback.bind_target_step(batch, {"target": main}, [layer])
            assert main.qsa_310_step is not None
        with patch.object(qsa_generic, "_tp_group", return_value=group), \
                patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
            actual = run(qsa_generic)
            expected_rows = [512] if world == 16 else [256, 512]
            assert [call.args[0].size(0) for call in gather.call_args_list] == expected_rows
        for result, expected in zip(actual, reference):
            torch.testing.assert_close(result, expected, atol=0, rtol=0)


def check_ple(group, rank, world):
    # A checkpoint shard boundary need not coincide with a TP partition.
    scope = helpers("../models/qwen4_exp/ple_embedding.py", "lookup_cpu", "_DecodeRows")
    scope["np"] = np
    rows = torch.arange(127 * 8).view(127, 8).bfloat16()
    ends = [39, 80, len(rows)]
    shards = [(i, "weight", left, right) for i, (left, right) in enumerate(zip([0, *ends], ends))]
    handles = {i: NS(get_tensor=lambda key, part=rows[a:b]: part) for i, _, a, b in shards}
    reader = NS(shards=shards, rows=len(rows), width=8,
                _cpu_shard_files=handles, _cpu_shard_ends=np.array(ends))
    ids = torch.tensor([[0, 15, 16, 31, 32, 38, 39, 48], [63, 64, 79, 80, 96, 112, 126, 127]])
    width = 128 // world
    expected = torch.cat([rows.half(), torch.zeros(1, 8).half()])[ids]
    for decoder in (None, scope["_DecodeRows"](reader, prefetch=False)):
        reader._decode_rows = decoder
        result = scope["lookup_cpu"](reader, ids, rank * width, (rank + 1) * width, torch.float16)
        dist.all_reduce(result, group=group)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def check_experts(group, rank, world):
    """Every selected expert must contribute exactly once, even for an idle rank."""
    route = helpers("fused_moe/token_dispatcher.py", "_local_expert_routes")["_local_expert_routes"]
    total, top = 256, 8
    count = total // world
    for cyclic in (False, True):
        owners = torch.arange(total)
        owned = owners[rank::world] if cyclic else owners.split(count)[rank]
        table = torch.full((total,), -1, dtype=torch.int32)
        table[owned] = torch.arange(count, dtype=torch.int32)
        for n in (1, 3, 8, 128, 1024):
            # Row 0 routes only to rank 0. The last row routes to the last rank.
            ids = (torch.arange(n * top).reshape(n, top) * 127 + 5) % total
            ids[0] = torch.arange(top) * (world if cyclic else 1)
            if n > 1:
                ids[-1] = total - 1 - ids[0]
            # Integers keep the sum exactly representable in FP32.
            weights = torch.arange(1, top + 1).float().expand(n, -1).clone()
            local_weights, local_ids = route(weights, ids.int(), table)
            valid = table[ids] >= 0
            assert local_ids.dtype == torch.int32 and local_ids.shape == ids.shape
            assert local_ids.min() >= 0 and local_ids.max() < count
            assert torch.equal(local_ids[valid], table[ids][valid])
            assert torch.equal(local_weights, weights * valid)
            assert torch.equal(weights[0], torch.arange(1, top + 1).float())
            hits = valid.int()
            partial = (local_weights * (1 + owned[local_ids.long()])).sum(-1)
            dist.all_reduce(hits, group=group)
            dist.all_reduce(partial, group=group)
            assert torch.equal(hits, torch.ones_like(hits))
            torch.testing.assert_close(partial, (weights * (1 + ids)).sum(-1), atol=0, rtol=0)


def check_draft_pairs(group, rank, world):
    """Exchange only (score, global index), including ties and padded rows."""
    width = 248320 // world
    _, bind = argmax_fixture()
    sent = []

    def gather(pair, dim):
        assert pair.dtype == torch.float32 and pair.shape[-1] == 2
        sent.append(pair.numel() * pair.element_size())
        out = [torch.empty_like(pair) for _ in range(world)]
        dist.all_gather(out, pair, group=group)
        return torch.cat(out, dim=dim)

    _, draft = bind(world, rank, width, NS(), gather)
    for n in (1, 3, 8):
        scores = torch.full((n, width * world), -5., dtype=torch.float16)
        for i in range(n):
            scores[i, width * (i % world) + 17] = 4
        scores[0, -4] = 6
        scores[:, -3:] = 9
        if n > 1:
            scores[1, [2, width - 1, width]] = 5
        local = scores[:, rank * width:(rank + 1) * width]
        result = draft.get_top_tokens(local)
        assert torch.equal(result, scores[:, :-3].argmax(-1))
    assert sent == [8, 24, 64]


def worker(rank, world):
    dist.init_process_group("gloo", init_method="file:///tmp/qwen4-tp", rank=rank, world_size=world,
                            timeout=timedelta(seconds=45))
    try:
        check_groups(dist.group.WORLD, 4000, 1031, (0, 1))
        check_groups(dist.group.WORLD, 65536 - 256, 256, (0,))
        if world == 16:
            check_groups(dist.group.WORLD, 65536 - 512, 512, (0,))
        check_packed(dist.group.WORLD, rank, world)
        check_ple(dist.group.WORLD, rank, world)
        check_experts(dist.group.WORLD, rank, world)
        check_draft_pairs(dist.group.WORLD, rank, world)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["2"], ["4"], ["8"], ["16"]):
        sys.exit("Use check_cpu.sh --tp 2, 4, 8 or 16 without -O")
    torch.set_num_interop_threads(1)
    # assert_close loads SymPy lazily in the pinned images. Share those pages
    # across forked ranks so TP16 fits the same 2 GiB test container as TP2.
    torch.testing.assert_close(torch.zeros(1), torch.zeros(1))
    world = int(sys.argv[1])
    mp.start_processes(worker, args=(world,), nprocs=world, start_method="fork")
    print(f"PASS: TP{world} CPU/Gloo, ordered Top512 IDs, packed attention, cache writes, PLE, EP and draft pairs")
