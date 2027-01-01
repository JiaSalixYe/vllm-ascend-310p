# SPDX-License-Identifier: Apache-2.0
"""单芯实测 QSA 缩短打分宽度时的分数、选组顺序和耗时，无需模型权重。"""
import argparse
import json
import math
import statistics
import time

import torch
import torch.nn.functional as F


FULL = 98304
WIDTHS = (4096, 16384, 32768)
TOP = 512
PAGE = 288
METHODS = ("reference", "narrow", "padded")


def run(q, cache, visible, width, method):
    # 与 contiguous_kv.direct_scores 一致。保留空页偏移和 FP16 乘、FP32 归约。
    count = FULL if method == "reference" else width
    keys = cache.narrow(0, PAGE, count).squeeze(1)
    scaled = q.flatten(0, 1) * (1 / math.sqrt(q.shape[-1]))
    values = (scaled @ keys.T).float().view(q.shape[0], 4, -1).relu().sum(1)
    if method == "padded":
        values = F.pad(values, (0, FULL - count), value=-math.inf)
    # 与 pair_scores.choose 一致。每行单独选组，不能对最后的索引排序再比较。
    cols = torch.arange(values.shape[-1], device=values.device)
    masked = values.masked_fill(cols >= visible[:, None], -math.inf)
    best = [torch.where(visible[i:i+1] <= TOP, cols[:TOP],
                        masked[i].topk(TOP, sorted=False).indices) for i in range(q.shape[0])]
    return values, best


def inputs(kind, device):
    # 先在主机生成，同一份输入可在 CPU、NPU 两种模式复用。
    g = torch.Generator().manual_seed(310)
    q = torch.randn((2, 4, 128), generator=g)
    if kind == "ties":
        # 不同非零分值各自大量重复，使第 512 名也可能出现并列。
        q.fill_(1)
        keys = (1 + torch.arange(FULL + PAGE) % 5).float()[:, None, None].expand(-1, 1, 128).contiguous()
    else:
        keys = torch.randn((FULL + PAGE, 1, 128), generator=g)
        if kind == "zeros":
            q.zero_()
        elif kind == "tiny":
            q.mul_(2 ** -12)
    return q.half().to(device), keys.half().to(device)


def metadata(pair, device):
    # 原图中读取 group_meta[:2, 1]，保留非连续步长。
    return torch.tensor([[0, pair[0]], [0, pair[1]]], dtype=torch.long, device=device)[:, 1]


def host(output):
    scores, indices = output
    return scores.cpu(), [row.cpu() for row in indices]


def compare(expected, actual, pair, stats, kind):
    for row, n in enumerate(pair):
        a, b = expected[0][row, :n], actual[0][row, :n]
        x, y = expected[1][row], actual[1][row]
        # 逐位比较有效分数。不可见列不参与，最终 512 个索引全部参与。
        scores_ok = (a.dtype == b.dtype == torch.float32 and bool(torch.isfinite(a).all())
                     and torch.equal(a.view(torch.int32), b.view(torch.int32)))
        ordered = torch.equal(x, y)
        same_set = ordered or torch.equal(x.sort().values, y.sort().values)
        stats["rows"] += 1
        stats["score_fail"] += int(not scores_ok)
        stats["set_fail"] += int(not same_set)
        stats["order_only_fail"] += int(same_set and not ordered)
        if not (scores_ok and ordered):
            stats["ok"] = False
            stats.setdefault("first_failure", dict(kind=kind, visible=pair, row=row,
                                                   scores_ok=scores_ok, same_set=same_set, ordered=ordered))


def benchmark(q, cache, width, reps, warmup, sync):
    visible = metadata((width - 1, width), q.device)
    times = {m: [] for m in METHODS}
    for m in METHODS:
        for _ in range(warmup):
            run(q, cache, visible, width, m)
    sync()
    # 三轮轮换先后次序，每轮仅在计时边界同步，循环内没有读回或逐次等待。
    for offset in range(len(METHODS)):
        for m in METHODS[offset:] + METHODS[:offset]:
            sync()
            start = time.perf_counter_ns()
            for _ in range(reps):
                run(q, cache, visible, width, m)
            sync()
            times[m].append((time.perf_counter_ns() - start) / (1000 * reps))
    return {m: round(statistics.median(t), 3) for m, t in times.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if min(args.reps, args.warmup) < 1:
        parser.error("计时和预热次数均须为正数")
    torch.set_num_threads(1)
    if args.cpu:
        device = torch.device("cpu")
        sync = lambda: None
    else:
        import torch_npu
        torch.npu.set_device(0)
        torch_npu.npu.set_compile_mode(jit_compile=False)
        device = torch.device("npu:0")
        sync = torch.npu.synchronize
    results = {w: {m: dict(ok=True, rows=0, score_fail=0, set_fail=0, order_only_fail=0)
                   for m in METHODS[1:]} for w in WIDTHS}
    for kind in ("zeros", "ties", "tiny", "random"):
        q, cache = inputs(kind, device)
        for w in WIDTHS:
            for pair in ((0, 0), (511, 512), (512, 513), (513, 513), (575, 576),
                         (w // 2 - 1, w // 2), (w - 1, w), (w, w)):
                visible = metadata(pair, device)
                ref = host(run(q, cache, visible, w, "reference"))
                for m in METHODS[1:]:
                    actual = host(run(q, cache, visible, w, m))
                    compare(ref, actual, pair, results[w][m], kind)
    # 最后一组为普通随机输入，性能数据仅覆盖打分、掩码和选组。
    for w in WIDTHS:
        results[w]["median_us"] = benchmark(q, cache, w, args.reps, args.warmup, sync)
        print(json.dumps(dict(device=str(device), width=w, full=FULL, reps=args.reps,
                              warmup=args.warmup, rounds=3, **results[w])), flush=True)
    return int(not all(results[w][m]["ok"] for w in WIDTHS for m in METHODS[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
