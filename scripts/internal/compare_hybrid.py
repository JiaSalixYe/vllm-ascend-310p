# SPDX-License-Identifier: Apache-2.0
"""按用例比较 bench_hybrid 的完整运行，首轮单列，避免把预热混入稳态。"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_logs(paths):
    groups = defaultdict(list)
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        if any(line.startswith("RESULT=") and line != "RESULT=0" for line in lines):
            raise ValueError(f"{path} 标记为执行失败")
        for line in lines:
            if line.startswith("METRIC "):
                data = json.loads(line[7:])
                groups[data["case"]].append(data)
    if not groups:
        raise ValueError("没有可比较的指标")
    return groups


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("两侧用例不一致")
    report = {}
    for name, old in before.items():
        new = after[name]
        if len(old) != len(new) or len(old) < 2:
            raise ValueError(f"{name} 两侧各需一轮预热与相同次数的复测")
        signatures = {(r["prompt"], r["output"], r["sha"]) for r in old + new}
        if len(signatures) != 1:
            raise ValueError(f"{name} 输入长度、输出长度或输出摘要不一致")
        prompt, output, digest = signatures.pop()
        item = dict(prompt=prompt, output=output, sha=digest, repeats=len(old) - 1)
        for field in ("ttft", "elapsed", "decode"):
            if field == "decode" and output <= 1:
                continue
            a, b = (median(r[field] for r in rows[1:]) for rows in (old, new))
            if a <= 0 or b <= 0:
                raise ValueError(f"{name} 中 {field} 无效")
            item[field] = dict(before=a, after=b, delta_pct=100 * (b / a - 1))
        item["first_ttft"] = [old[0]["ttft"], new[0]["ttft"]]
        report[name] = item
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", nargs="+", type=Path, required=True)
    parser.add_argument("--after", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(read_logs(args.before), read_logs(args.after)), indent=2))
