# SPDX-License-Identifier: Apache-2.0
"""Deterministic workloads. Context sizes include the generation budget."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    tokens: int = 0
    output: int = 32
    question: str = ""
    expected: str = ""

    @property
    def uses_chat(self):
        return self.kind in ("chat", "single", "multi", "sum")


SHORT = (
    Case("math", "chat", question="只回答数字，17 加 25 等于多少？", expected="42"),
    Case("extract", "chat", question="从「白鹭站气温为七度」中提取站名，只输出含站字的站名。", expected="白鹭站"),
    Case("code", "chat", question="只输出 Python 表达式 sum(range(1, 11, 2)) 的值。", expected="25"),
)
P40 = json.loads(Path(__file__).with_name("p40.json").read_text())
LENGTHS = (4, 16, 32, 64, 128, 192, 256)
SUITES = ("basic", "parallel", "concurrent", "long256", "boundary", "retrieval", "isolation", "p40", "continuation")


def long_case(k, kind="multi"):
    return Case(f"{kind}-{k}k", kind, k * 1024 - 256, 256)


def cases(suite):
    if suite == "basic":
        return list(SHORT)
    if suite == "concurrent":
        prompts = [Case(f"copy-{i}", "chat", output=48, expected=code,
                        question="请原样输出这组数字，只输出数字，不要添加其他文字：" + code)
                   for i, code in enumerate(("631846251790", "816547901326", "319402876155", "710938462589"))]
        return [SHORT[0], *prompts, *prompts, SHORT[0]]
    if suite == "long256":
        return [SHORT[0], long_case(8), SHORT[0], long_case(256), SHORT[0]]
    if suite == "parallel":
        # Cross the generic prefill chunk, dense/sparse boundary and a full P96 chunk.
        edges = [Case(f"edge-{n}", "station", n, 32)
                 for n in (255, 256, 257, 2047, 2048, 2049, 4097)]
        return [*SHORT, *edges, long_case(8), SHORT[0]]
    if suite == "continuation":
        return [long_case(8, "raw")]
    if suite == "boundary":
        return [Case(f"boundary-{n}", "station", n, 32) for n in
                (2047, 2048, 2049, 4095, 4096, 4097, 49152, 81919, 81920, 81921)]
    if suite == "retrieval":
        return [long_case(k, kind) for k in LENGTHS for kind in ("single", "multi", "sum")]
    if suite == "isolation":
        return [SHORT[0], long_case(256), SHORT[0], long_case(128), SHORT[0]]
    if suite == "p40":
        return [Case(row["name"], "raw" if row["name"] == "full" else "station",
                     row["input"], row["output"]) for row in P40]
    raise ValueError("Unknown suite")


def chat_frame(encode):
    """Extract the service's single-turn wrapper without re-tokenizing padded IDs."""
    marker = "代码模板定位标记563079"
    anchor = encode(marker, False)
    wrapped = encode(marker, True)
    matches = [i for i in range(len(wrapped)) if wrapped[i:i+len(anchor)] == anchor]
    if not anchor or len(matches) != 1 or not matches[0] or matches[0] + len(anchor) >= len(wrapped):
        raise ValueError("Cannot isolate the user message in the chat template")
    start = matches[0]
    return wrapped[:start], wrapped[start+len(anchor):]


def build(case, encode):
    """encode(text, chat) returns IDs from the service under test."""
    if case.kind == "chat":
        return encode(case.question, True), case.expected
    station = case.kind == "station"
    count, width = (3000, 4) if station else (1400, 5)
    weather = ("晴", "阴", "多云")
    possessive = "的" if station else ""
    rows = encode("".join(
        f"站点{i:0{width}d}{possessive}读数为{(7919*i+5483)%10000:04d}，天气为{weather[i%3]}。\n"
        for i in range(count)), False)
    if not rows:
        raise ValueError("Empty filler")
    # Count the wrapper inside the original context budget. Keep absolute record offsets.
    ids, end_turn = chat_frame(encode) if case.uses_chat else ([], [])

    def pad(end):
        n = end - len(ids)
        if n < 0:
            raise ValueError("Prompt sections overlap")
        ids.extend((rows * (n // len(rows) + 1))[:n])

    if station:
        tail = "请比较各站读数，分段撰写分析报告。"
        answer = ""
    else:
        ids.extend(encode("请仔细读取观测日志，记住其间的档案校验码。\n", False))
        n = case.tokens
        offsets = (512, n // 2, n - min(1888, n // 5))
        tags = ("青松", "白鹭", "红梅")
        codes = (625814, 381729, 946213)
        if case.kind == "single":
            offsets = (n // 2,)
            tail, answer = "\n只回答青松的六位校验码。\n答案：", str(codes[0])
        elif case.kind == "sum":
            tail = "\n青松和红梅的校验码相加是多少？只回答数字。\n答案："
            answer = str(codes[0] + codes[2])
        else:
            tail = "\n任务结束。只回答三个档案的六位校验码，依照青松、白鹭、红梅的顺序，用逗号分隔。\n答案："
            answer = ",".join(map(str, codes))
        for offset, tag, code in zip(offsets, tags, codes):
            pad(offset)
            ids.extend(encode(f"\n【重要档案】{tag}的六位校验码为{code}。\n", False))
    suffix = encode(tail, False) + end_turn
    pad(case.tokens - len(suffix))
    return ids + suffix, answer
