# SPDX-License-Identifier: Apache-2.0
"""Deterministic workloads. Context sizes include the generation budget."""
from dataclasses import dataclass, replace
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
        return self.kind in ("chat", "integer", "single", "multi", "sum")


SHORT = (
    Case("math", "chat", question="只回答数字，17 加 25 等于多少？", expected="42"),
    Case("extract", "chat", question="从「白鹭站气温为七度」中提取站名，只输出含站字的站名。", expected="白鹭站"),
    Case("code", "chat", question="只输出 Python 表达式 sum(range(1, 11, 2)) 的值。", expected="25"),
)
P40 = json.loads(Path(__file__).with_name("p40.json").read_text())
LENGTHS = (4, 16, 32, 64, 128, 192, 256)
MIXED_SUITES = ("mixed", "mixed-digits")
CONCURRENT_SUITES = ("concurrent", *MIXED_SUITES, "mtp-overlap")
INTEGER_SUITES = ("objective", "objective-extra")
SUITES = ("basic", *INTEGER_SUITES, "parallel", *CONCURRENT_SUITES, "long256", "boundary", "mtp-tail",
          "retrieval", "isolation", "p40", "continuation")


def long_case(k, kind="multi"):
    return Case(f"{kind}-{k}k", kind, k * 1024 - 256, 256)


def stream_case(prompt, output, *, retrieval=False):
    if (type(prompt) is not int or type(output) is not int
            or min(prompt, output) <= 0 or prompt + output > 262144):
        raise ValueError("Use positive counts and at most 262144 total tokens")
    if type(retrieval) is not bool:
        raise ValueError("Invalid retrieval mode")
    if retrieval:
        if prompt < 4096 or output < 32:
            raise ValueError("Retrieval needs at least 4096 prompt tokens and a 32-token output budget")
        return Case("stream-multi", "multi", prompt, output)
    return Case("stream", "station", prompt, output)


def _objective():
    """Small labelled A/B set, including six delayed repeats of the indexing task."""
    stations = ("青松", "白鹭", "红梅")
    values = [10, 21, 37, 49, 58, 70]
    for j in range(12):
        a, b = 11 + 7 * j, 9 + 3 * (j % 7)
        codes = [134811 + 5513 * j, 361528 + 3721 * j, 810672 + 1713 * j]
        table = "、".join(f"{station} {code}" for station, code in zip(stations, codes, strict=True))
        numbers = [a + 2, b - 1, a + 6, a + 4, a + 8]
        index = j % len(values)
        questions = (
            ("sum", f"只输出一个十进制整数。客车里有 {a} 名乘客。第一次停车有 {b} 人上车，"
                    f"然后有 {j} 人下车。现在车上有多少名乘客？", a + b - j),
            ("python", "执行下列 Python 代码会打印哪个整数？只输出整数。\n"
                       f"print(sum(range({j}, {j + 10}, 2)))", sum(range(j, j + 10, 2))),
            ("table", f"各站数据如下。{table}。{stations[j % 3]}的编号是多少？只输出该站编号的六位数字。", codes[j % 3]),
            ("logic", f"测量持续时间均以秒计。实验甲为 {a} 秒，实验乙为 {b} 秒，实验丙为 {a + b} 秒。"
                      "最长的一项比最短的一项多多少秒？只回答一个整数。", a + b - min(a, b)),
            ("order", "Please reply only with the second largest integer among "
                      + ", ".join(map(str, numbers[:-1])) + f", and {numbers[-1]}.", sorted(numbers)[-2]),
            ("python-list", f"只输出 Python 表达式的结果，不需要代码或解释。\n{values}[{index}]", values[index]),
        )
        for category, question, expected in questions:
            number = index if category == "python-list" else j
            yield Case(f"{category}-{number}", "integer", output=40, question=question, expected=str(expected))


def _extra():
    """Separate holdout. Vary operand order, range steps, list indices and rank positions."""
    import random

    rng = random.Random(31042)
    for j in range(32):
        a, b, c = rng.sample(range(12, 90), 3)
        c = min(c, a + b - 1)
        start, step, terms = rng.randrange(1, 41), rng.choice([2, 3, 4, 5]), rng.randrange(3, 9)
        stop = start + step * terms
        values = rng.sample(range(10, 100), 6)
        pos = rng.randrange(len(values))
        codes = rng.sample(range(100000, 1000000), 3)
        station = rng.randrange(3)
        times = rng.sample(range(11, 150), 3)
        for kind, question, expected in (
            ("sum", f"仓库原有{a}箱，入库{b}箱，再发出{c}箱，还剩几箱？只输出一个整数。", a + b - c),
            ("python", f"执行以下 Python 代码，只输出打印的整数。\nprint(sum(range({start}, {stop}, {step})))",
             sum(range(start, stop, step))),
            ("table", f"甲站 {codes[0]}，乙站 {codes[1]}，丙站 {codes[2]}。只输出{'甲乙丙'[station]}站的六位编号。",
             codes[station]),
            ("logic", f"三人用时分别是{times[0]}秒、{times[1]}秒、{times[2]}秒，最长与最短相差几秒？只输出整数。",
             max(times) - min(times)),
            ("order", f"Return only the second largest integer in {values}.", sorted(values)[-2]),
            ("python-list", f"只输出下列 Python 表达式的整数结果。\n{values}[{pos}]", values[pos]),
        ):
            yield Case(f"extra-{kind}-{j}", "integer", output=40, question=question, expected=str(expected))


def cases(suite, effort="off"):
    if effort != "off":
        if suite not in INTEGER_SUITES or effort != "low":
            raise ValueError("Low reasoning is available only for integer suites")
        return [replace(case, output=512) for case in cases(suite)]
    if suite == "basic":
        return list(SHORT)
    if suite == "objective":
        return list(_objective())
    if suite == "objective-extra":
        return list(_extra())
    if suite == "concurrent":
        prompts = [Case(f"copy-{i}", "chat", output=48, expected=code,
                        question="请原样输出这组数字，只输出数字，不要添加其他文字：" + code)
                   for i, code in enumerate(("631846251790", "816547901326", "319402876155", "710938462589"))]
        return [SHORT[0], *prompts, *prompts, SHORT[0]]
    if suite in MIXED_SUITES:
        # Unequal lengths make the scheduler mix prefill and speculative decode.
        instruction = ("\n青松的校验码是多少？只输出六位阿拉伯数字，不要前缀、标点或解释。"
                       if suite == "mixed-digits" else "")
        prompts = [Case(f"single-{length}", "single", length, 48, question=instruction, expected=code)
                   for length, code in zip((4353, 4735, 5137, 6015),
                                           ("358924", "671239", "843120", "934251"), strict=True)]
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
    if suite == "mtp-tail":
        # Leave a different remainder for the last verification step. Run
        # the same inputs once with room to spare and once at a 3072 limit.
        return [Case(f"tail-{n}", "station", 3072 - n, n) for n in range(40, 49)]
    if suite == "mtp-overlap":
        # Identical requests expose discrepancies when an active decode
        # shares a forward with the next request's prefill.
        prompts = [Case(f"overlap-{i}", "station", 3025, 47) for i in range(4)]
        return [SHORT[0], *prompts, *prompts, SHORT[0]]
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
    if case.kind in ("chat", "integer"):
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
            if case.expected:
                codes = (case.expected,)
            tail = case.question or "\n只回答青松的六位校验码。\n答案："
            answer = str(codes[0])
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
