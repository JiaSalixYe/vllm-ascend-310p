# SPDX-License-Identifier: Apache-2.0
"""Offline checks shared by live runs and paired CI reports."""
from collections import Counter
import math
import re

from .cases import P40, cases, digest


def grade(text, answer, kind):
    """Only relax horizontal spacing at separators for multi-code chat answers."""
    if not answer:
        return True, None
    text = text.strip()
    exact = text == answer
    text = text.replace("，", ",")
    if kind == "multi":
        text = re.sub(r"[ \t]*,[ \t]*", ",", text)
    return text == answer, exact


def checked_ids(ids):
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected a non-empty token ID list")
    return ids


def validate(row):
    ids = checked_ids(row["ids"])
    if not re.fullmatch("[0-9a-f]{64}", row["prompt_sha256"]):
        raise ValueError("Invalid prompt hash")
    if type(row["answer_ok"]) is not bool:
        raise ValueError("Invalid answer verdict")
    if not isinstance(row["top"], list) or len(row["top"]) != len(ids):
        raise ValueError("Missing per-token top logprobs")
    for token, top in zip(ids, row["top"]):
        if not isinstance(top, dict) or len(top) < 5 or f"token_id:{token}" not in top or not all(
            key.startswith("token_id:") and key[9:].isdigit() and
            type(v) in (int, float) and math.isfinite(v) for key, v in top.items()
        ):
            raise ValueError("Need finite logprobs keyed by token ID")
    if digest(ids) != row["output_sha256"]:
        raise ValueError("Output hash mismatch")


def compare_rows(a, b, atol):
    validate(a)
    validate(b)
    for key in ("name", "prompt_sha256", "input", "budget"):
        if a[key] != b[key]:
            raise ValueError(f"Cannot compare different {key}")
    issues = []
    if a["ids"] != b["ids"]:
        common = min(len(a["ids"]), len(b["ids"]))
        index = next((i for i in range(common) if a["ids"][i] != b["ids"][i]), common)
        issues.append(f"first token divergence at {index + 1}")
    if a["finish"] != b["finish"]:
        issues.append("finish reason changed")
    # After a different prediction the two models no longer see the same prefix.
    for i, (x, y) in enumerate(zip(a["top"], b["top"])):
        if x.keys() != y.keys():
            issues.append(f"top candidates changed at {i + 1}")
            break
        delta = max(abs(x[k] - y[k]) for k in x)
        if delta > atol:
            issues.append(f"top logprob delta {delta:.6g} at {i + 1}")
            break
        if a["ids"][i] != b["ids"][i]:
            break
    return issues


def evaluate(report, atol):
    suite = report["suite"]
    plan = cases(suite)
    rows = report["rows"]
    if report["schema"] not in (1, 2) or len(rows) != len(plan):
        raise ValueError("Unknown schema or incomplete run")
    issues = []
    for i, (case, row) in enumerate(zip(plan, rows)):
        validate(row)
        if (row["name"] != case.name or row["budget"] != case.output or
                not 0 < len(row["ids"]) <= case.output or row["input"] <= 0 or
                (case.tokens and row["input"] != case.tokens) or
                row["finish"] not in ("length", "stop")):
            raise ValueError(f"Invalid record at step {i + 1}")
        if row["finish"] == "length" and len(row["ids"]) != case.output:
            raise ValueError("Inconsistent completion length")
        if report["schema"] == 2:
            if case.kind == "station":
                if row["format_ok"] is not None:
                    raise ValueError("Unexpected format verdict for open-ended generation")
            elif type(row["format_ok"]) is not bool or (row["format_ok"] and not row["answer_ok"]):
                raise ValueError("Invalid format verdict")
            if case.uses_chat and row["finish"] != "stop":
                issues.append(f"{case.name}: answer did not stop naturally")
        if not row["answer_ok"]:
            issues.append(f"{case.name}: answer mismatch")
        if suite != "p40" and repetition(row["ids"]) >= 4:
            issues.append(f"{case.name}: repeated 32-gram (review required)")
        if suite == "p40":
            for key in ("prompt_sha256", "output_sha256"):
                if row[key] != P40[i][key]:
                    issues.append(f"{case.name}: historical {key} differs")
        if ((suite in ("isolation", "long256") and i in (2, 4)) or
                (suite in ("parallel", "concurrent") and i == len(plan) - 1)):
            issues.extend(f"after {rows[i-1]['name']}: {e}" for e in compare_rows(rows[0], row, atol))
    if suite == "concurrent":
        width = (len(plan) - 2) // 2
        peak = report.get("peak_running")
        if type(peak) is not int or peak != width:
            issues.append(f"expected {width} requests running together, observed {peak}")
        for solo, batch in zip(rows[1:1+width], rows[1+width:-1], strict=True):
            if solo["prompt_sha256"] != batch["prompt_sha256"] or solo["ids"] != batch["ids"]:
                issues.append(f"{solo['name']}: serial and concurrent token IDs differ")
    return issues


def compare(a, b, atol):
    if a["schema"] != b["schema"]:
        raise ValueError("Report schema mismatch")
    if a["suite"] != b["suite"]:
        raise ValueError("Suite mismatch")
    issues = [f"{label}: {issue}" for label, report in (("baseline", a), ("candidate", b))
              for issue in evaluate(report, atol)]
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"]), 1):
        issues.extend(f"{i}/{x['name']}: {e}" for e in compare_rows(x, y, atol))
    return issues


def repetition(ids):
    counts = Counter(tuple(ids[i:i+32]) for i in range(len(ids)-31))
    return max(counts.values(), default=0)
