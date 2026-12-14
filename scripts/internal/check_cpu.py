# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual 310P eager code with synthetic projected keys on CPU."""
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from qwen4_exp import qsa_long as impl

torch.set_num_threads(1)


class QSATest(unittest.TestCase):
    def test_pruned_group_top(self):
        # Distinct scores avoid assuming any hardware-specific ordering of ties.
        n = 20480
        scores = torch.randperm(n, generator=torch.Generator().manual_seed(31)).float()
        scores = torch.stack([scores.roll(i * 7) for i in range(32)])
        offsets = torch.arange(32, dtype=torch.int32)[:, None]
        chosen = impl.group_top(scores, offsets, torch.arange(16, dtype=torch.int32))
        expected = scores.topk(512, dim=1).indices
        torch.testing.assert_close(chosen.long().sort().values, expected.sort().values)

    def test_contiguous_page_boundary(self):
        from qwen4_exp.contiguous_kv import slots

        actual, valid = slots(torch.tensor([287]), 288, torch.tensor(1152), torch.arange(4))
        self.assertEqual(actual.tolist(), [2300, 2301, 2302, 2303, 2304, 2304, 2304])
        self.assertEqual(valid.tolist(), [True] * 5 + [False, False])

    def test_replay_reuses_group_metadata(self):
        from qwen4_exp.replay_index import ReplayIndex, replay_groups

        builder = type("QSAIndexerMetadataBuilder", (), {})()
        group = NS(layer_names=["raw", "compressed"], get_metadata_builder=lambda _: builder)
        indexer = NS(raw_key_cache=NS(prefix="raw"), compressed_key_cache=NS(prefix="compressed"))
        state = NS(_graph_qsa_layers=[NS(indexer=indexer)])
        groups = [[group]]
        wrapped = replay_groups(state, groups)
        self.assertIsInstance(wrapped[0][0], ReplayIndex)
        self.assertIs(wrapped, replay_groups(state, groups))

    def test_real_budget(self):
        # Ascending group scores, shuffled physical pages, exclude future groups.
        table = torch.arange(32, -1, -1)
        cache = torch.zeros(33, 16, 1, 128)
        cache[table, :, 0, 0] = torch.arange(528.).reshape(33, 16)
        for start, end in [(2046, 2050), (2048, 2056), (2055, 2063), (2060, 2061)]:
            pos = torch.arange(start, end)
            q = torch.ones(len(pos), 4, 128)
            ids, valid = impl._selected_tokens(q, cache, table, pos, 4, 2048, last_pos=end-1)
            for i, n in enumerate(range(start + 1, end + 1)):
                first = max(0, n // 4 * 4 - 2048)
                self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(first, n)))

    def test_128k_last_tile(self):
        # Only the final eight queries, with the full 32768-group index.
        table = torch.arange(255, -1, -1)
        cache = torch.zeros(256, 128, 1, 128)
        cache[table, :, 0, 0] = torch.arange(32768.).reshape(256, 128)
        p = torch.arange(131064, 131072)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 128), cache, table, p, 4, 2048, last_pos=131071)
        for i, n in enumerate(range(131065, 131073)):
            self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(n//4*4 - 2048, n)))

    def test_tied_scores(self):
        p = torch.arange(12, 20)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 8), torch.zeros(2, 4, 1, 8),
                                           torch.tensor([1, 0]), p, 4, 8, last_pos=19)
        for i, n in enumerate(range(13, 21)):
            selected = ids[i, valid[i]].tolist()
            self.assertEqual(len(set(selected)), 8 + n % 4)
            self.assertTrue(all(0 <= x < n for x in selected))
            self.assertTrue(set(range(n - n % 4, n)).issubset(selected))

    def test_paged_chunk_equivalence(self):
        torch.manual_seed(17)
        n, dim, budget = 39, 8, 8
        q = torch.randn(n, 2, dim)
        k, v = torch.randn(2, n, 1, dim)
        # Positive scores with distinct group ranking. Pooling and page writes are real.
        hidden = torch.rand(n, 1, dim)
        iq = torch.rand(n, 4, dim)
        expected = []
        for end in range(1, n + 1):
            full = end // 4 * 4
            pooled = hidden[:full].reshape(full // 4, 4, dim).mean(1)
            scores = (iq[end-1] @ pooled.T).relu().sum(0)
            groups = scores.argsort(descending=True)[:budget // 4].tolist()
            indices = [4*g+j for g in groups for j in range(4)] + list(range(full, end))
            weights = (q[end-1] @ k[indices, 0].T * dim**-0.5).softmax(-1)
            expected.append(weights @ v[indices, 0])
        table = torch.tensor([[3, 1, 4, 0, 2]])
        for ends in ([n], [3, 7, 9, 14, 23, 32, n], range(1, n+1)):
            with self.subTest(ends=ends):
                cache = torch.zeros(5, 2, 8, 1, dim).unbind(1)
                raw_cache = NS(key_cache=torch.zeros(1, 4, 1, dim), rope_position_cache=None)
                group_cache = NS(kv_cache=torch.zeros(3, 4, 1, dim))
                idx = NS(compress_ratio=4, index_head_dim=dim, raw_key_cache=raw_cache,
                         compressed_key_cache=group_cache, project_qk=lambda h, p: (iq[p], h),
                         normalize_compressed_keys=lambda x, p: x)
                out = torch.empty_like(q)
                start = 0
                for stop in ends:
                    s = slice(start, stop)
                    p = torch.arange(start, stop)
                    raw = NS(logical_positions=p, num_actual_tokens=len(p),
                             query_start_loc=torch.tensor([0, len(p)]),
                             block_table=torch.tensor([[0]]), slot_mapping=p % 4)
                    main = NS(block_table=table, slot_mapping=table[0, p//8]*8+p%8)
                    comp = NS(block_table=torch.tensor([[2, 0, 1]]))
                    impl.sparse_paged_qsa(idx, hidden[s], p, q[s], k[s], v[s], cache,
                                          out[s], main, raw, comp, dim**-0.5, budget)
                    start = stop
                torch.testing.assert_close(out, torch.stack(expected), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    print("CPU torch", torch.__version__, flush=True)
    unittest.main(verbosity=2)
