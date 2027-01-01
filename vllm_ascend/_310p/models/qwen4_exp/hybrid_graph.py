# SPDX-License-Identifier: Apache-2.0
"""在单请求 K=1 的 TP2 路径上按真实长度选择 QSA 验证图。"""
import os


def graph_limit(batch, budget, buckets=()):
    """返回能容纳两行的最小 token 上限。0 表示回退至原始全宽图。"""
    if (batch.num_reqs != 1 or batch.num_reqs_after_padding != 1
            or batch.num_tokens != 2 or batch.num_tokens_after_padding != 2
            or batch.pcp is not None or getattr(batch, "is_dummy", False) or batch.is_prefilling_np.any()
            or batch.num_draft_tokens_per_req is None or batch.num_draft_tokens_per_req[0] != 1):
        return 0
    end = int(batch.num_computed_tokens_np[0]) + 2
    if end < 2 or int(batch.seq_lens_np[0]) != end:
        return 0
    if end <= budget:
        return budget
    for limit in buckets:
        if end <= limit:
            return limit
    return 0


def use_short_graph(batch, budget):
    return graph_limit(batch, budget) == budget


def read_buckets(value, max_len):
    if not value:
        return ()
    limits = tuple(int(s) for s in value.split(","))
    if (len(limits) > 2 or tuple(sorted(set(limits))) != limits
            or any(n not in (16384, 65536, 131072) or n >= max_len for n in limits)):
        raise ValueError("QSA 最多支持两个递增的 16K、64K 或 128K 档")
    return limits


def short_tables(budget, device):
    """按原 slots 的布局保留 2048 个组内位置及 3 个尾部位置，包括被掩蔽的槽。"""
    import torch
    pos = torch.arange(budget, device="cpu")[:, None]
    end = (pos + 1) // 4 * 4
    col = torch.arange(budget, device="cpu")[None, :]
    tail = end + torch.arange(3, device="cpu")
    valid = torch.cat((col < end, tail <= pos), dim=1)
    ids = torch.cat((torch.minimum(col, pos), torch.minimum(tail, pos)), dim=1) + 1152
    return ids.to(device), valid.to(device)


def graph_manager(base, optimized):
    if not (optimized and os.environ.get("VLLM_310P_HYBRID") == "1"
            and os.environ.get("VLLM_310P_SHORT_GRAPH") == "1"):
        return base

    class HybridGraphManager(base):
        # 各套图的描述符完全相同，输入和输出沿用同一组持久缓冲区。
        # 仅替换当前 manager 的图字典，保留原生事件、通信和 metadata 更新路径。
        _short_graphs = None
        _bucket_graphs = None

        def capture(self, model, model_state, *args, **kwargs):
            super().capture(model, model_state, *args, **kwargs)
            if not self.graphs or getattr(model_state, "_graph_long_qsa", None) is None:
                return
            normal = self.graphs
            captured = {}
            try:
                for limit in (0, *getattr(model_state, "_qsa_buckets", ())):
                    self.graphs = {}
                    model_state._capture_short_qsa = limit == 0
                    model_state._capture_qsa_limit = limit
                    super().capture(model, model_state, *args, **kwargs)
                    if self.graphs.keys() != normal.keys():
                        raise RuntimeError("各档 QSA 图的描述符不匹配")
                    captured[limit] = self.graphs
                self._short_graphs = captured.pop(0)
                self._bucket_graphs = captured
                self._seen_paths = set()
                print("HYBRID_GRAPH_READY", len(normal), len(self._short_graphs), tuple(captured), flush=True)
            finally:
                self.graphs = normal
                model_state._capture_short_qsa = False
                model_state._capture_qsa_limit = 0

        def run_fullgraph(self, desc):
            if self._short_graphs is None:
                return super().run_fullgraph(desc)
            state = self.model_runner.model_state
            limit = getattr(state, "_replay_qsa_limit", 0)
            selected = self._short_graphs if state._replay_short_qsa else self._bucket_graphs.get(limit)
            path = "short" if state._replay_short_qsa else (limit if selected else "long")
            if path not in self._seen_paths:
                print("HYBRID_GRAPH_REPLAY", path, flush=True)
                self._seen_paths.add(path)
            if selected is None:
                return super().run_fullgraph(desc)
            normal = self.graphs
            self.graphs = selected
            try:
                return super().run_fullgraph(desc)
            finally:
                self.graphs = normal

        def release_graphs(self):
            self._short_graphs = None
            self._bucket_graphs = None
            super().release_graphs()

    return HybridGraphManager
