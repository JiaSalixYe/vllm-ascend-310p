# SPDX-License-Identifier: Apache-2.0
"""Conservative answer extraction for synthetic integer questions. Never run model text."""
import re


_NUMBER = r"-?[0-9]{1,12}"
_ANSWER = rf"(?:\*\*({_NUMBER})\*\*|({_NUMBER}))"
_LABELED = re.compile(
    rf"(?:(?:(?:答案|结果|输出|(?:(?:站点|青松|白鹭|红梅|[甲乙丙]站)的)?编号)[是为]?|answer(?: is)?|result(?: is)?)"
    rf"[ \t]*[:：]?[ \t]*)?{_ANSWER}[。.]?", re.IGNORECASE
)
_SUM = re.compile(rf"([0-9]{{1,12}}(?:[ \t]*[+-][ \t]*[0-9]{{1,12}}){{1,8}})[ \t]*=[ \t]*{_ANSWER}")
_WITH_WORK = re.compile(rf"({_NUMBER})[ \t]*(?:（([^（）]+)）|\(([^()]+)\))")
_DURATION = r"([0-9]{1,12})[ \t]*秒"
_EXTREMA = re.compile(rf"最长为{_DURATION}[，,]最短为{_DURATION}[，,][ \t]*(.+)")
_EXPERIMENTS = re.compile(
    rf"最长的是实验[甲乙丙]（{_DURATION}）[，,]最短的是实验[甲乙丙]（{_DURATION}）[，,][ \t]*(.+)"
)


def extract_integer(text, finish):
    """Extract without seeing the expected answer. Reject partial and conflicting responses."""
    if finish != "stop":
        return None, "truncated"
    body = text.strip()
    if re.fullmatch(_NUMBER, body):
        return body, "plain"
    body = body.replace("−", "-")
    match = _LABELED.fullmatch(body)
    if match:
        return match[1] or match[2], "formatted"

    work = _WITH_WORK.fullmatch(body)
    if work:
        lines = [work[2] or work[3], work[1]]
    else:
        lines = [s.strip() for s in body.splitlines() if s.strip()]
    if len(lines) == 3 and lines[1] in ("输出：", "输出:", "答案：", "答案:"):
        lines.pop(1)
    if not 1 <= len(lines) <= 2:
        return None, "unparsed"
    if len(lines) == 2 and _LABELED.fullmatch(lines[0]):
        lines.reverse()
    extrema = _EXTREMA.fullmatch(lines[0]) or _EXPERIMENTS.fullmatch(lines[0])
    expression = extrema[3] if extrema else lines[0]
    if expression.startswith("**") and expression.endswith("**"):
        expression = expression[2:-2]
    equation = _SUM.fullmatch(expression)
    if not equation:
        return None, "unparsed"
    expr = re.sub("[ \t]", "", equation[1])
    answer = equation[2] or equation[3]
    if extrema and (expr != f"{extrema[1]}-{extrema[2]}" or int(extrema[1]) < int(extrema[2])):
        return None, "inconsistent"
    if sum(map(int, re.findall(r"[+-]?[0-9]+", expr))) != int(answer):
        return None, "inconsistent"
    if len(lines) == 2:
        repeated = _LABELED.fullmatch(lines[1])
        if not repeated or (repeated[1] or repeated[2]) != answer:
            return None, "inconsistent"
    return answer, "equation"


def verdict(text, expected, finish):
    number, kind = extract_integer(text, finish)
    return dict(final_integer=number, result_kind=kind, final_ok=number == expected,
                integer_only=kind == "plain")


def validate_verdict(row, expected):
    number = row["final_integer"]
    kind = row["result_kind"]
    known = kind in ("plain", "formatted", "equation")
    if (kind not in ("truncated", "unparsed", "inconsistent") and not known
            or (kind == "truncated") != (row["finish"] != "stop")
            or (not known and number is not None)
            or (known and (not isinstance(number, str) or not re.fullmatch(_NUMBER, number)))
            or row["final_ok"] is not (number == expected)
            or row["integer_only"] is not (kind == "plain")
            or (row["finish"] == "stop" and row["answer_ok"] != (kind == "plain" and number == expected))):
        raise ValueError("Invalid final integer verdict")
