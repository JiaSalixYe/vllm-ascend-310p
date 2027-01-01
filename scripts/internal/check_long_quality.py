# SPDX-License-Identifier: Apache-2.0
"""对照 Qwen4 长图的贪心输出。仅请求本机，标准输出为 JSONL，绝不记录生成原文。"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys


# 数量根据模型分词器预估。核对接口实际计数，防止短输入误充长图测试。
CASES = {
    "single": (100, 2600, 3700, "738192"),
    "logic": (168, 4200, 6000, "17"),
    "code": (272, 7300, 8800, "26"),
    "multi": (562, 16385, 18500, "615208,907431,284650"),
    "far": (2190, 65537, 72000, "289417,746025,513802"),
}
SUITES = {"quick": ("single", "logic", "code", "multi"), "extended": ("far",)}


def payload(case):
    count, _, _, expected = CASES[case]
    material = "这是一段用于测试长上下文首字延迟的重复材料，内容不包含任何问题，只用于填充上下文窗口。"
    lines = [f"[{i}] {material}" for i in range(count)]
    if case == "single":
        lines.insert(4, "青松站的验收编号为 738192。")
        question = "青松站的验收编号是多少？只输出六位数字。"
    elif case == "logic":
        lines.insert(count // 5, "记录甲：乙箱比甲箱多 5 个零件。")
        lines.insert(4 * count // 5, "记录乙：甲箱有 12 个零件。")
        question = "根据两处记录，乙箱共有几个零件？只回答十进制整数。"
    elif case == "code":
        lines.insert(count // 3, "程序的初始列表为 nums = [4, 7, 11, 3, 1]。")
        question = "使用上文的初始列表，Python 代码 print(nums[2] * 2 + nums[0]) 输出什么？只输出整数。"
    else:
        # 记录顺序与要求的回答顺序不同。多点题同时检查顺序和每一位数字。
        b, c, a = expected.split(",")
        for pos, station, code in ((8, "甲", a), (count // 2, "乙", b), (9 * count // 10, "丙", c)):
            lines.insert(pos, f"{station}站的核验码为 {code}。")
        question = "按乙站、丙站、甲站的顺序列出三站的六位核验码。只输出三个号码，用英文逗号隔开。"
    prompt = "\n".join(lines) + "\n\n" + question
    return dict(model="qwen4", temperature=0, seed=310, max_tokens=64, stream=False,
                chat_template_kwargs={"reasoning_effort": "off"},
                messages=[{"role": "user", "content": prompt}])


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def request_body(case):
    return json.dumps(payload(case), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def score(case, text, finish):
    # 客观正确允许粗体、中文逗号和空白。严格正确只允许首尾留白。
    expected = CASES[case][3]
    answer = text.strip()
    if finish != "stop":
        return False, False
    normalized = re.sub(r"\*\*([0-9]+)\*\*", r"\1", answer)
    normalized = re.sub(r"\s*[,，]\s*", ",", normalized)
    return normalized == expected, answer == expected


def measure(case):
    body = request_body(case)
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=1200)
    try:
        conn.request("POST", "/v1/chat/completions", body.encode(), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise ValueError(f"{case} 收到 HTTP {resp.status}")
        data = json.loads(resp.read())
    finally:
        conn.close()
    choice, = data["choices"]
    # 不读取 reasoning_content，不从解释中挑选可能正确的数字。
    text = choice["message"].get("content") or ""
    finish = choice["finish_reason"]
    ok, strict = score(case, text, finish)
    usage = data["usage"]
    row = dict(case=case, prompt=usage["prompt_tokens"], output=usage["completion_tokens"],
               input_sha=digest(body), sha=digest(text), ok=ok, strict=strict, finish=finish)
    validate(row)
    return row


def validate(row):
    case = row["case"]
    _, lo, hi, _ = CASES[case]
    if (row["input_sha"] != digest(request_body(case))
            or not re.fullmatch("[0-9a-f]{64}", row["sha"])
            or type(row["prompt"]) is not int or not lo <= row["prompt"] <= hi
            or type(row["output"]) is not int or not 1 <= row["output"] <= 64
            or type(row["strict"]) is not bool or type(row["ok"]) is not bool
            or row["finish"] not in ("stop", "length")
            or (row["strict"] and not row["ok"]) or (row["ok"] and row["finish"] != "stop")):
        raise ValueError(f"{case} 请求摘要、计数或判分字段不符")


def read_log(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line == "RESULT=0" or re.fullmatch(r"\d{4}-\d\d-\d\dT[\d:+.-]+Z?", line):
            continue
        row = json.loads(line)
        validate(row)
        if row["case"] in rows:
            raise ValueError("重复的用例")
        rows[row["case"]] = row
    if not any(set(rows) == set(suite) for suite in SUITES.values()):
        raise ValueError("缺少完整的用例组")
    return rows


def compare(before, after):
    if before.keys() != after.keys() or any(before[k]["prompt"] != after[k]["prompt"] for k in before):
        raise ValueError("用例或实际输入长度不一致")
    delta = {field: [k for k in before if before[k][field] != after[k][field]]
             for field in ("sha", "output", "finish")}
    lost = [k for k in before if before[k]["ok"] and not after[k]["ok"]]
    format_lost = [k for k in before if before[k]["strict"] and not after[k]["strict"]]
    truncated = [k for k in before if before[k]["finish"] == "stop" and after[k]["finish"] == "length"]
    code = 1 if lost or format_lost or truncated else 3 if any(delta.values()) else 0
    return dict(status=("regression" if code == 1 else "review" if code else "unchanged"),
                cases=len(before), correct=[sum(r["ok"] for r in group.values()) for group in (before, after)],
                strict=[sum(r["strict"] for r in group.values()) for group in (before, after)],
                wrong_after=[k for k in after if not after[k]["ok"]], lost=lost, format_lost=format_lost,
                truncated=truncated, changed=delta), code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--suite", choices=SUITES, default="quick", help="默认四条。extended 只测 64K 以上。")
    modes.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    try:
        if args.compare:
            result, code = compare(*(read_log(path) for path in args.compare))
            print(json.dumps(result))
            return code
        for case in SUITES[args.suite]:
            print(json.dumps(measure(case)), flush=True)
        return 0
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError) as exc:
        # 避免异常信息夹带原始响应或思考过程。
        print(f"请求失败或日志无效（{type(exc).__name__}）", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
