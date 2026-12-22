# SPDX-License-Identifier: Apache-2.0
"""Check PLE decode on six natural prompts, first pass and repeat, on an idle local server."""
import argparse
import json

from . import __main__ as runner
from .cases import SHORT, digest
from .checks import compare_rows
from .stream import measure

PROMPTS = (
    "请用生活中的例子解释，为什么下过雨的夜晚路面反光会影响司机判断距离？写一篇四百字左右的科普文章。",
    "请写一段放在小说开头的文字，描写一位年轻的修表师在旧车站偶遇故人。写约五百字，重点写声音和气味。",
    "用 Python 写一个可重复运行的日程冲突检测函数，说明算法和时间复杂度，提供三个具体测试用例，解释边界条件。",
    "Write a practical guide for a small community garden about saving water during dry weather. Include an example weekly schedule and explain your choices in about 400 words.",
    "Explain to a first-year physics student how a solar cell works, starting with the role of light, and explain why its efficiency is limited. Use around 350 words.",
    "一个小镇打算把闲置的校舍改造成图书馆，请拟一份完整的改造计划，包含分期、预算和日常运营建议，约五百字。",
)


def run(k):
    if runner.running_requests():
        raise ValueError("Use an idle, exclusive server")
    warm = runner.run_case(SHORT[0])
    if not warm["answer_ok"]:
        raise ValueError("Warmup failed")
    samples = [runner.encode(text, True) for text in PROMPTS]
    reference = []
    passes = []
    for turn in range(2):
        tokens = seconds = offered = accepted = 0
        runs = []
        for i, prompt in enumerate(samples):
            row, timing = measure(prompt, 128, k)
            if (timing["prefix_hits"] or timing["decode_tps"] is None or len(row["ids"]) != 128
                    or row["max_repeat_32"] >= 4):
                raise ValueError(f"Unexpected cache hit, length or repetition on prompt {i + 1}")
            if turn:
                issues = compare_rows(reference[i], row, 0)
                if issues:
                    raise ValueError(f"Prompt {i + 1} changed on repeat: {issues}")
            else:
                reference.append(row)
            tokens += len(row["ids"]) - timing["first_packet_tokens"]
            seconds += timing["last_token_s"] - timing["ttft_s"]
            offered += timing["offered"]
            accepted += timing["accepted"]
            top = digest([dict(sorted(step.items())) for step in row["top"]])
            runs.append(dict(prompt_sha256=row["prompt_sha256"], output_sha256=row["output_sha256"],
                             top_sha256=top, **timing))
        passes.append(dict(tokens=tokens, seconds=seconds, decode_tps=tokens / seconds, offered=offered,
                           accepted=accepted, runs=runs))
    if issues := compare_rows(warm, runner.run_case(SHORT[0]), 0):
        raise ValueError(f"Warmup prompt changed: {issues}")
    return dict(k=k, passes=passes, decode_tps=sum(p["tokens"] for p in passes) / sum(p["seconds"] for p in passes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-inference", action="store_true", required=True)
    parser.add_argument("--k", type=int, choices=range(8), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.k), allow_nan=False))


if __name__ == "__main__":
    main()
