# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in client. No model imports, container management or remote hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
import math
from pathlib import Path
import re
import sys
import time
from threading import Barrier, BrokenBarrierError
import urllib.error
import urllib.request
from uuid import uuid4

from .cases import CONCURRENT_SUITES, INTEGER_SUITES, MIXED_SUITES, P40, SUITES, build, cases, digest
from .checks import check_choice, checked_ids, compare, evaluate, grade, repetition, validate
from .integer import verdict

RESULTS = Path(__file__).resolve().parents[2] / "results/accuracy"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(endpoint, payload):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request("http://127.0.0.1:8000/" + endpoint,
                                 json.dumps(dict(model="qwen4", **payload)).encode(),
                                 {"Content-Type": "application/json"})
    # Generic paged QSA can take more than 30 minutes for a full 256K prefill.
    prompt = payload.get("prompt")
    long_request = endpoint == "v1/completions" and isinstance(prompt, list) and len(prompt) >= 128 * 1024
    with client.open(req, timeout=5000 if long_request else 1800) as response:
        return json.load(response)


def encode(text, chat, effort="off"):
    if chat:
        payload = dict(messages=[dict(role="user", content=text)], add_generation_prompt=True,
                       chat_template_kwargs=(dict(enable_thinking=False) if effort == "off"
                                             else dict(reasoning_effort=effort)))
    else:
        payload = dict(prompt=text, add_special_tokens=False)
    return checked_ids(post("tokenize", payload)["tokens"])


def run_case(case, golden=None, *, barrier=None, delay=0.0, cache_salt=None, effort="off"):
    if effort != "off" and (effort != "low" or case.kind != "integer"):
        raise ValueError("Unsupported reasoning mode")
    prompt, answer = build(case, encode if effort == "off" else lambda text, chat: encode(text, chat, effort))
    key = digest(prompt)
    if golden and key != golden["prompt_sha256"]:
        raise ValueError(f"{case.name}: P40 input mismatch before generation")
    payload = dict(prompt=prompt, max_tokens=case.output, temperature=0, seed=310,
                   ignore_eos=bool(golden), return_token_ids=True,
                   logprobs=10 if case.kind == "single" and case.expected else 5,
                   return_tokens_as_token_ids=True)
    if effort == "low":
        payload["skip_special_tokens"] = False
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    if barrier is not None:
        barrier.wait(timeout=30)
        if delay:
            time.sleep(delay)
    reply = post("v1/completions", payload)
    choice, = reply["choices"]
    check_choice(choice, prompt)
    ids = checked_ids(choice["token_ids"])
    usage = reply["usage"]
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != len(ids):
        raise ValueError("Usage counts do not match token IDs")
    if golden and len(ids) != case.output:
        raise ValueError("P40 generation stopped early")
    if not isinstance(choice["text"], str) or not choice["text"].strip():
        raise ValueError("Empty completion")
    text = choice["text"].strip()
    if effort == "low":
        # Qwen4 pre-fills <think>. Do not grade numbers inside the reasoning segment.
        if text.count("</think>") != 1:
            if choice["finish_reason"] != "length" or "</think>" in text:
                raise ValueError("Missing or ambiguous end of reasoning")
            text = ""
        else:
            text = text.split("</think>")[1].strip().removesuffix("<|im_end|>").strip()
    if golden and answer:
        text = text.splitlines()[0] if text else ""
    answer_ok, format_ok = grade(text, answer, case.kind)
    row = dict(name=case.name, prompt_sha256=key, input=len(prompt), budget=case.output,
               ids=ids, output_sha256=digest(ids), top=choice["logprobs"]["top_logprobs"],
               finish=choice["finish_reason"], answer_ok=answer_ok, format_ok=format_ok,
               max_repeat_32=repetition(ids))
    if case.kind == "integer":
        row["value_ok"] = re.findall(r"-?[0-9]+", text) == [answer]
        row.update(verdict(text, answer, row["finish"]))
    if case.kind == "single" and case.expected:
        # Keep strict grading. A correct number with a prefix is a format failure.
        row["value_ok"] = re.findall(r"[0-9]+", text) == [answer]
    validate(row)
    return row


def running_requests():
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open("http://127.0.0.1:8000/metrics", timeout=10) as response:
        gauges = [float(line.split()[-1]) for line in response.read().decode().splitlines()
                  if line.startswith("vllm:num_requests_running{")]
    if len(gauges) != 1 or not gauges[0].is_integer() or gauges[0] < 0:
        raise ValueError("Expected one engine request gauge")
    return int(gauges[0])


def run_concurrent(plan, report):
    # Match the same four prompts by submission order, never by completion time.
    width = (len(plan) - 2) // 2
    if running_requests():
        raise ValueError("Use an idle, dedicated service for concurrent tests")
    rows = report["rows"]
    rows.extend(run_case(case) for case in plan[:1 + width])
    barrier = Barrier(width)
    peak = 0
    with ThreadPoolExecutor(max_workers=width) as pool:
        pending = []
        for i, case in enumerate(plan[1 + width:-1]):
            opts = {"delay": 0.06 * i} if report["suite"] in MIXED_SUITES else {}
            pending.append(pool.submit(run_case, case, barrier=barrier, **opts))
        while not all(f.done() for f in pending):
            peak = max(peak, running_requests())
            wait(pending, timeout=0.1)
        rows.extend(f.result() for f in pending)
    rows.append(run_case(plan[-1]))
    report["peak_running"] = peak
    print(f"Observed peak running requests: {peak}/{width}")


def objective_metrics(rows):
    metrics = [("Exact answer", "answer_ok"), ("Correct integer", "value_ok")]
    if all("final_ok" in r for r in rows):
        metrics.extend([("Final integer", "final_ok"), ("Integer only", "integer_only")])
    return metrics


def objective_summary(pairs):
    """Count changes on the first occurrence of each question, leaving repeats for stability checks."""
    first = {}
    for old, new in pairs:
        first.setdefault(old["name"], (old, new))
    print(f"Paired objective questions {len(first)}, repeat checks {len(pairs) - len(first)}")
    for label, key in objective_metrics(r for pair in pairs for r in pair):
        before = {name for name, (a, _) in first.items() if a[key]}
        after = {name for name, (_, b) in first.items() if b[key]}
        print(f"{label} {len(before)}/{len(first)} -> {len(after)}/{len(first)}, "
              f"gained {len(after - before)}, lost {len(before - after)}")
        if key == "final_ok":
            print("Final integer regressions:", ", ".join(sorted(before - after)) or "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("plan", "run", "compare"):
        p = sub.add_parser(command, allow_abbrev=False)
        if command != "compare":
            p.add_argument("suite", choices=SUITES)
            p.add_argument("--reasoning-effort", choices=("off", "low"), default="off")
        if command == "run":
            p.add_argument("--profile", choices=["A", "B", "C", "D", "generic", "FP16"], required=True)
            p.add_argument("--allow-inference", action="store_true", required=True)
        if command == "compare":
            p.add_argument("baseline", type=Path)
            p.add_argument("candidate", type=Path)
            p.add_argument("--timings", action="store_true",
                           help="Compare medians after two saved streaming reports pass the accuracy check")
        if command != "plan":
            p.add_argument("--atol", type=float, default=0.001)
    args = parser.parse_args()
    if args.action != "compare":
        plan = cases(args.suite, args.reasoning_effort)
    if args.action == "plan":
        for i, case in enumerate(plan, 1):
            print(i, case.name, case.tokens or "chat", "+", case.output)
        return 0
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("atol must be finite and non-negative")
    if args.action == "compare":
        if args.baseline.samefile(args.candidate):
            parser.error("Use two different reports")
        baseline = json.loads(args.baseline.read_text())
        candidate = json.loads(args.candidate.read_text())
        issues = compare(baseline, candidate, args.atol)
        pairs = list(zip(baseline["rows"], candidate["rows"], strict=True))
        exact_ids = sum(x["ids"] == y["ids"] for x, y in pairs)
        exact_top = sum(x["ids"] == y["ids"] and x["top"] == y["top"] for x, y in pairs)
        print(f"Exact generated IDs {exact_ids}/{len(pairs)} requests, "
              f"exact IDs and returned top logprobs {exact_top}/{len(pairs)} requests", flush=True)
        if baseline["suite"] in INTEGER_SUITES:
            objective_summary(pairs)
        if args.timings and not issues:
            from .stream import compare_timings

            print(compare_timings(baseline, candidate))
    else:
        RESULTS.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = RESULTS / f"{args.suite}-{args.profile}-{uuid4().hex}.json"
        report = dict(schema=3 if args.suite in INTEGER_SUITES else 2,
                      profile=args.profile, suite=args.suite, atol=args.atol, rows=[])
        if args.suite in INTEGER_SUITES:
            report["reasoning_effort"] = args.reasoning_effort
        if args.suite in CONCURRENT_SUITES:
            run_concurrent(plan, report)
        else:
            for i, case in enumerate(plan):
                print(f"Running {i + 1}: {case.name}", flush=True)
                row = run_case(case, P40[i] if args.suite == "p40" else None, effort=args.reasoning_effort)
                report["rows"].append(row)
                if row["format_ok"] is not None:
                    print(f"answer_ok={row['answer_ok']}, format_ok={row['format_ok']}, finish={row['finish']}")
                print(f"tokens {row['input']} + {len(row['ids'])}, max_repeat_32={row['max_repeat_32']}")
        issues = evaluate(report, args.atol)
        if args.suite in INTEGER_SUITES:
            first = {}
            for row in report["rows"]:
                first.setdefault(row["name"], row)
            rows = list(first.values())
            for label, key in objective_metrics(rows):
                print(f"{label} {sum(r[key] for r in rows)}/{len(rows)}")
            for kind in ("truncated", "inconsistent", "unparsed"):
                print(kind, sum(r["result_kind"] == kind for r in rows))
        report["issues"] = issues
        with target.open("x") as f:
            json.dump(report, f, allow_nan=False)
        print(target.name)
    for issue in issues:
        print(issue, file=sys.stderr)
    return int(bool(issues))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, BrokenBarrierError, ValueError, KeyError, TypeError, IndexError, AttributeError, urllib.error.URLError) as exc:
        print(f"Invalid run or report: {exc}", file=sys.stderr)
        sys.exit(2)
