# SPDX-License-Identifier: Apache-2.0
"""Single-host HCCL probe for Qwen4 TP traffic. No checkpoint or serving process."""
import json
import math
import re
import shutil
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

WARMUP, SAMPLES, REPEATS = 5, 32, 10


def check_idle(info, devices):
    # Fail closed on an unrecognized table or process list. Some boards expose
    # several logical devices under a single physical card.
    rows = re.findall(r"\|\s+\d+\s+(\d+)\s+\|\s+\S+:\S+\s+\|\s+(\d+)\s+(\d+)\s*/\s*(\d+)", info)
    cards = re.findall(r"\|\s+\d+\s+310P\w*\s+\|\s+(\S+)\s+\|\s+\S+\s+(\d+)\b", info)
    if (not rows or len(cards) != len(rows) or any(s != "OK" or int(t) >= 80 for s, t in cards)
            or len({row[0] for row in rows}) != len(rows)
            or "No running processes" not in info
            or re.search(r"\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|", info)):
        raise SystemExit("Cannot confirm idle, healthy 310P devices below 80 C. Check npu-smi info.")
    idle = {i for i, load, used, total in rows if int(load) == 0 and int(total) - int(used) >= 4096}
    if not set(devices).issubset(idle):
        raise SystemExit("Requested devices are missing, busy or low on memory")


def preflight(devices, memory_gib):
    info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    check_idle(info, devices.split(","))
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    if available < (memory_gib + 4) * 1024**2 or shutil.disk_usage(".").free < 4 * 1024**3:
        raise SystemExit("Insufficient host memory or disk headroom")


def cases(tp):
    # Sizes describe the local send buffer, not physical link traffic.
    # One live request verifies 1..8 rows. Four simultaneous requests
    # of equal width add the 12..32 row sizes (4, 8 already covered).
    for rows in (*range(1, 9), *range(12, 33, 4), 256, 1024, 2048):
        yield f"hidden_{rows}", "all_reduce", "float16", rows * 2048
    yield "draft_logits", "all_gather", "float16", math.ceil(248320 / tp)
    yield "draft_pair", "all_gather", "float32", 2
    rows = 2048 // (tp * 32) * (tp * 32)
    if rows:
        yield f"qsa_{rows}", "all_gather", "int32", rows * 512 // tp


def summary(times):
    ordered = sorted(times)
    return {f"p{p}": round(ordered[math.ceil(p * len(times) / 100) - 1], 3) for p in (50, 95, 100)}


def read_wall(log):
    """Extract one complete run. Ignore non-JSON startup logs and never echo them."""
    times = {}
    tp = None
    for line in log:
        if not line.lstrip().startswith("{"):
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "case" not in row:
            continue
        if tp is None:
            tp = row["tp"]
            if type(tp) is not int or tp < 2:
                raise ValueError("Invalid TP")
            shapes = {name: (op, dtype, n * (2 if dtype == "float16" else 4))
                      for name, op, dtype, n in cases(tp)}
        name = row["case"]
        if (name in times or (row["tp"], row["warmup"], row["samples"], row["repeats"])
                != (tp, WARMUP, SAMPLES, REPEATS)
                or shapes.get(name) != (row["op"], row["dtype"], row["input_bytes"])):
            raise ValueError("Duplicate or incompatible case")
        wall = row["wall_us"]
        values = tuple(wall[key] for key in ("p50", "p95", "p100"))
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or not 0 < values[0] <= values[1] <= values[2]):
            raise ValueError("Invalid timing")
        times[name] = values
    if not times or times.keys() != shapes.keys():
        raise ValueError("Incomplete HCCL probe")
    return tp, {name: times[name] for name in shapes}


def wall_report(first, second=None):
    """Use the same timer for both sides, including small transfers without device timings."""
    tp, a = first
    title = f"{'case':16} {f'TP{tp} p50':>12} {'p95':>12}"
    if second is not None:
        other, b = second
        if a.keys() != b.keys():
            raise ValueError("Different case sets")
        title += f" {f'TP{other} p50':>12} {'p95':>12} {'p50 delta':>12}"
    rows = ["HCCL synchronized wall time (us), slowest rank per sample", title]
    for name, (p50, p95, _) in a.items():
        row = f"{name:16} {p50:12.3f} {p95:12.3f}"
        if second is not None:
            row += f" {b[name][0]:12.3f} {b[name][1]:12.3f} {b[name][0] - p50:+12.3f}"
        rows.append(row)
    return "\n".join(rows)


def measure(torch, dist, device, rank, tp, name, op, dtype, elements):
    gather = dist.all_gather_single if hasattr(dist, "all_gather_single") else dist.all_gather_into_tensor
    x = torch.full((elements,), rank + 1, dtype=getattr(torch, dtype), device=device)
    if op == "all_reduce":
        def run():
            dist.all_reduce(x)
        run()
        correct = torch.eq(x, tp * (tp + 1) // 2).all()
        x.zero_()  # Repeated sums stay finite without resetting in the timed block.
    else:
        out = x.new_empty((tp * elements,))

        def run():
            gather(out, x)
        run()
        expected = torch.arange(1, tp + 1, device=device).to(x.dtype)
        correct = (out.view(tp, -1) == expected[:, None]).all()
    if not correct.item():
        raise RuntimeError(f"{name} returned incorrect data on rank {rank}")
    for _ in range(WARMUP):
        run()
    torch.npu.synchronize()
    times, wall = [], []
    for _ in range(SAMPLES):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        before = time.perf_counter_ns()
        start.record()
        for _ in range(REPEATS):
            run()
        end.record()
        torch.npu.synchronize()
        wall.append((time.perf_counter_ns() - before) / (1000 * REPEATS))
        times.append(start.elapsed_time(end) * 1000 / REPEATS)

    # Collect timing metadata only after the measured NPU operations.
    local = torch.tensor(times + wall, device=device, dtype=torch.float32)
    all_times = local.new_empty(tp * 2 * SAMPLES)
    gather(all_times, local)
    if rank == 0:
        data = all_times.view(tp, 2, SAMPLES).tolist()
        ranks = [r[0] for r in data]
        walls = [r[1] for r in data]
        if not all(math.isfinite(t) and t > 0 for r in walls for t in r):
            raise RuntimeError(f"Invalid elapsed time for {name}")
        event_ok = all(math.isfinite(t) and t > 0 for r in ranks for t in r)
        if not event_ok:
            ranks = walls
        slowest = [max(group) for group in zip(*ranks)]
        print(json.dumps(dict(case=name, op=op, tp=tp, dtype=dtype, input_bytes=x.numel()*x.element_size(),
                              timer="npu_event" if event_ok else "synchronized_wall",
                              wall_us=summary([max(group) for group in zip(*walls)]),
                              warmup=WARMUP, samples=SAMPLES, repeats=REPEATS, slowest_us=summary(slowest),
                              rank_us=[summary(r) for r in ranks])), flush=True)


def check_compute(torch, device):
    # A healthy management status does not guarantee a responsive compute queue.
    x = torch.ones((32, 32), device=device, dtype=torch.float16)
    if not ((x @ x) == 32).all().item():
        raise RuntimeError(f"{device} failed the local FP16 check before HCCL initialization")


def worker(rank, tp):
    import torch
    import torch_npu  # noqa: F401 - register NPU and HCCL
    import torch.distributed as dist

    if tp < 2 or tp != torch.npu.device_count():
        raise RuntimeError("Expected one local rank per visible NPU")
    device = torch.device(f"npu:{rank}")
    print(f"[{device}] checking local FP16", file=sys.stderr, flush=True)
    torch.npu.set_device(device)
    check_compute(torch, device)
    print(f"[{device}] FP16 OK, initializing HCCL", file=sys.stderr, flush=True)
    # A private tmpfs store avoids hostname resolution in a networkless container.
    dist.init_process_group("hccl", init_method="file:///tmp/hccl-store", rank=rank,
                            world_size=tp, timeout=timedelta(seconds=90))
    try:
        with torch.inference_mode():
            for case in cases(tp):
                measure(torch, dist, device, rank, tp, *case)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        try:
            runs = []
            for path in sys.argv[2:]:
                with Path(path).open(encoding="utf-8") as log:
                    runs.append(read_wall(log))
            print(wall_report(*runs))
        except (OSError, TypeError, ValueError, KeyError, OverflowError):
            sys.exit("Use one complete HCCL run per file, from the same probe version.")
    elif len(sys.argv) == 4 and sys.argv[1] == "--check":
        preflight(sys.argv[2], int(sys.argv[3]))
    else:
        import torch.multiprocessing as mp
        world = int(sys.argv[1])
        mp.spawn(worker, args=(world,), nprocs=world)
