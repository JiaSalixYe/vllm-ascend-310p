# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in client. No model imports, container management or remote hosts."""
import argparse
import json
import math
from pathlib import Path
import sys
import urllib.error
import urllib.request
from uuid import uuid4

from .cases import P40, SUITES, build, cases, digest
from .checks import checked_ids, compare, evaluate, grade, repetition, validate

RESULTS = Path(__file__).resolve().parents[2] / "results/accuracy"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(endpoint, payload):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request("http://127.0.0.1:8000/" + endpoint,
                                 json.dumps(dict(model="qwen4", **payload)).encode(),
                                 {"Content-Type": "application/json"})
    with client.open(req, timeout=1800) as response:
        return json.load(response)


def encode(text, chat):
    if chat:
        payload = dict(messages=[dict(role="user", content=text)], add_generation_prompt=True,
                       chat_template_kwargs=dict(enable_thinking=False))
    else:
        payload = dict(prompt=text, add_special_tokens=False)
    return checked_ids(post("tokenize", payload)["tokens"])


def run_case(case, golden=None):
    prompt, answer = build(case, encode)
    key = digest(prompt)
    if golden and key != golden["prompt_sha256"]:
        raise ValueError(f"{case.name}: P40 input mismatch before generation")
    payload = dict(prompt=prompt, max_tokens=case.output, temperature=0, seed=310,
                   ignore_eos=bool(golden), return_token_ids=True,
                   logprobs=5, return_tokens_as_token_ids=True)
    reply = post("v1/completions", payload)
    choice, = reply["choices"]
    ids = checked_ids(choice["token_ids"])
    usage = reply["usage"]
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != len(ids):
        raise ValueError("Usage counts do not match token IDs")
    if golden and len(ids) != case.output:
        raise ValueError("P40 generation stopped early")
    if not isinstance(choice["text"], str) or not choice["text"].strip():
        raise ValueError("Empty completion")
    text = choice["text"].strip()
    if golden and answer:
        text = text.splitlines()[0] if text else ""
    answer_ok, format_ok = grade(text, answer, case.kind)
    row = dict(name=case.name, prompt_sha256=key, input=len(prompt), budget=case.output,
               ids=ids, output_sha256=digest(ids), top=choice["logprobs"]["top_logprobs"],
               finish=choice["finish_reason"], answer_ok=answer_ok, format_ok=format_ok,
               max_repeat_32=repetition(ids))
    validate(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("plan", "run", "compare"):
        p = sub.add_parser(command, allow_abbrev=False)
        if command != "compare":
            p.add_argument("suite", choices=SUITES)
        if command == "run":
            p.add_argument("--profile", choices=["A", "B", "C", "D", "generic", "FP16"], required=True)
            p.add_argument("--allow-inference", action="store_true", required=True)
        if command == "compare":
            p.add_argument("baseline", type=Path)
            p.add_argument("candidate", type=Path)
        if command != "plan":
            p.add_argument("--atol", type=float, default=0.001)
    args = parser.parse_args()
    if args.action == "plan":
        for i, case in enumerate(cases(args.suite), 1):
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
    else:
        RESULTS.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = RESULTS / f"{args.suite}-{args.profile}-{uuid4().hex}.json"
        report = dict(schema=2, profile=args.profile, suite=args.suite, atol=args.atol, rows=[])
        for i, case in enumerate(cases(args.suite)):
            print(f"Running {i + 1}: {case.name}", flush=True)
            row = run_case(case, P40[i] if args.suite == "p40" else None)
            report["rows"].append(row)
            if row["format_ok"] is not None:
                print(f"answer_ok={row['answer_ok']}, format_ok={row['format_ok']}, finish={row['finish']}")
            print(f"tokens {row['input']} + {len(row['ids'])}, max_repeat_32={row['max_repeat_32']}")
        issues = evaluate(report, args.atol)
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
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, urllib.error.URLError) as exc:
        print(f"Invalid run or report: {exc}", file=sys.stderr)
        sys.exit(2)
