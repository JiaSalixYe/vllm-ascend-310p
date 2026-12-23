# SPDX-License-Identifier: Apache-2.0
"""Local, single-stream accuracy and MTP timing probe for an exclusive server."""
import argparse
from dataclasses import replace
import json
import math
import re
import secrets
from statistics import median
import time
import urllib.request
from uuid import uuid4

from . import __main__ as runner
from .cases import SHORT, build, cases, digest, stream_case
from .checks import check_choice, checked_ids, compare_rows, grade, repetition, validate


def counters(lines):
    """Read just the single-engine counters. Never include metric labels in reports."""
    values = {}
    for line in lines:
        if not line.startswith("vllm:"):
            continue
        name, _, labels = line[5:].partition("{")
        if name.startswith("spec_decode_num_") and name.endswith("_total"):
            key = name.removeprefix("spec_decode_num_").removesuffix("_total")
            if key == "accepted_tokens_per_pos":
                match = re.search(r'(?:^|,)\s*position="([0-9]+)"(?:,|})', labels)
                if not match:
                    raise ValueError("Missing MTP position")
                key = f"pos{int(match[1])}"
        elif name in ("prefix_cache_hits_total", "prefix_cache_queries_total",
                      "generation_tokens_total", "num_requests_running", "num_requests_waiting"):
            key = name.removesuffix("_total")
        else:
            continue
        value = float(line.split()[-1])
        if key in values or not value.is_integer() or value < 0:
            raise ValueError(f"Expected one nonnegative integer for {key}")
        values[key] = int(value)
    if any(values.get(key) != 0 for key in ("num_requests_running", "num_requests_waiting")):
        raise ValueError("Use an idle, dedicated server with metrics enabled")
    return values


def _check_drafts(k, output, drafts, offered, accepted, per_pos):
    if (type(k) is not int or not 0 <= k <= 7 or not isinstance(per_pos, list) or len(per_pos) != k
            or any(type(n) is not int or n < 0 for n in (drafts, offered, accepted, *per_pos))):
        raise ValueError("Invalid MTP counts")
    # Every round offers a first token. An accepted token at a later
    # position accounts for at least one more proposal in that round.
    if (bool(drafts) != bool(k) or not drafts + sum(per_pos[1:]) <= offered <= drafts * k
            or not sum(per_pos) == accepted <= min(offered, output)
            or any(a < b for a, b in zip([drafts] + per_pos, per_pos))):
        raise ValueError("Inconsistent MTP totals or no drafts observed")


def delta(before, after, k, output):
    required = {"prefix_cache_hits", "prefix_cache_queries", "generation_tokens"}
    if k:
        required.update(("drafts", "draft_tokens", "accepted_tokens"))
    if not required.issubset(before):
        raise ValueError("Missing token, prefix cache or MTP counters")
    if before.keys() != after.keys() or any(after[key] < value for key, value in before.items()):
        raise ValueError("Counters reset or changed during the run")
    diff = {key: after[key] - value for key, value in before.items()}
    if diff["prefix_cache_hits"] > diff["prefix_cache_queries"]:
        raise ValueError("Prefix cache hits exceed queried tokens")
    if diff["generation_tokens"] != output:
        raise ValueError("Token counter differs from the stream. Check for other clients.")
    if {key for key in diff if key.startswith("pos")} != {f"pos{i}" for i in range(k)}:
        raise ValueError("MTP positions differ from the requested K")
    per_pos = [diff[f"pos{i}"] for i in range(k)]
    drafts = diff.get("drafts", 0)
    offered = diff.get("draft_tokens", 0)
    accepted = diff.get("accepted_tokens", 0)
    _check_drafts(k, output, drafts, offered, accepted, per_pos)
    return dict(drafts=drafts, offered=offered, accepted=accepted, by_position=per_pos,
                accepted_per_round=[n / drafts for n in per_pos],
                prefix_hits=diff["prefix_cache_hits"], prefix_queries=diff["prefix_cache_queries"])


def read_stream(lines, prompt, budget, start, *, expected=None):
    text = []
    ids, top, packets = [], [], []
    usage = reason = None
    for line in lines:
        if not line.startswith(b"data: "):
            continue
        now = time.monotonic() - start
        if line.strip() == b"data: [DONE]":
            elapsed = now
            break
        event = json.loads(line[6:])
        if event.get("error"):
            raise ValueError("Server returned a stream error")
        usage = event.get("usage") or usage
        choices = event.get("choices", [])
        if len(choices) > 1 or (choices and reason is not None):
            raise ValueError("Unexpected extra or late completion in stream")
        for choice in choices:
            check_choice(choice, prompt)
            if expected is not None:
                text.append(choice.get("text") or "")
            tokens = choice.get("token_ids") or []
            if tokens:
                scores = choice["logprobs"]["top_logprobs"]
                if len(scores) != len(tokens):
                    raise ValueError("Stream scores and token IDs do not align")
                packets.append((now, len(tokens)))
                ids.extend(checked_ids(tokens))
                top.extend(scores)
            reason = choice.get("finish_reason") or reason
    else:
        raise ValueError("Missing end of stream")
    if (not packets or not usage or usage["prompt_tokens"] != len(prompt)
            or usage["completion_tokens"] != len(ids) or len(ids) > budget
            or reason not in ("stop", "length") or reason == "length" and len(ids) != budget):
        raise ValueError("Incomplete stream or inconsistent token counts")
    row = dict(name="stream", input=len(prompt), budget=budget, prompt_sha256=digest(prompt),
               ids=ids, top=top, finish=reason, output_sha256=digest(ids), answer_ok=True,
               format_ok=None, max_repeat_32=repetition(ids))
    if expected is not None:
        row["name"] = "stream-multi"
        row["answer_ok"], row["format_ok"] = grade("".join(text), expected, "multi")
    validate(row)
    ttft, first = packets[0]
    last_token = packets[-1][0]
    if not 0 < ttft <= last_token <= elapsed:
        raise ValueError("Invalid stream timing")
    span = last_token - ttft
    return row, dict(ttft_s=ttft, last_token_s=last_token, elapsed_s=elapsed,
                     first_packet_tokens=first, input_tps=len(prompt) / ttft,
                     decode_tps=(len(ids) - first) / span if span > 0 else None)


def snapshot(client):
    with client.open("http://127.0.0.1:8000/metrics", timeout=10) as response:
        return counters(response.read().decode().splitlines())


def _prime_prefix(prompt, salt):
    # Mamba align may skip every checkpoint inside a large prefill chunk.
    # Ending a request at the common prefix gives it a reusable checkpoint.
    reply = runner.post("v1/completions", dict(prompt=prompt, max_tokens=1, temperature=0, seed=310,
                                               return_token_ids=True, cache_salt=salt))
    choice, = reply["choices"]
    check_choice(choice, prompt)
    usage = reply["usage"]
    if (usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != 1
            or len(checked_ids(choice["token_ids"])) != 1 or choice["finish_reason"] not in ("stop", "length")):
        raise ValueError("Incomplete prefix priming request")


def _reusable_tokens(length, page_size):
    # Even an exact multiple needs at least one live token for the logits.
    return (length - 1) // page_size * page_size


def check_branches(length, budget, k, *, page_size=None):
    """Two independent cache namespaces, two different answers per namespace."""
    prompts = [replace(c, tokens=length, output=min(budget, 48)) for c in cases("mixed-digits")[1:3]]
    ids = [build(c, runner.encode)[0] for c in prompts]
    common = next((i for i, (a, b) in enumerate(zip(*ids, strict=True)) if a != b), None)
    if not common or len(ids[0]) != length:
        raise ValueError("Need two different prompts with a shared token prefix")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), runner.NoRedirect())
    salts = [secrets.token_urlsafe(32) for _ in prompts]
    baseline, hits = {}, []
    # Repeat each full prompt before another request can evict it. The
    # second namespace must start cold even though B has just been used.
    for step, case_id in enumerate((0, 0, 1, 1, 1, 0)):
        group, phase = divmod(step, 3)
        if phase == 2:
            _prime_prefix(ids[0][:common], salts[group])
        before = snapshot(client)
        row = runner.run_case(prompts[case_id], cache_salt=salts[group])
        stats = delta(before, snapshot(client), k, len(row["ids"]))
        if (row["prompt_sha256"] != digest(ids[case_id]) or row["finish"] != "stop"
                or not row["answer_ok"] or not row["format_ok"]):
            raise ValueError(f"Branch {step + 1} did not return the expected six digits")
        hit = stats["prefix_hits"]
        if phase == 0:
            valid_hit = hit == 0
        elif phase == 1:
            valid_hit = common < hit < length
        else:
            valid_hit = 0 < hit <= common
        if page_size is not None:
            valid_hit = valid_hit and hit % page_size == 0
            if phase == 1:
                valid_hit = valid_hit and hit == _reusable_tokens(length, page_size)
        if not 0 < stats["prefix_queries"] <= length or not valid_hit:
            raise ValueError(f"Branch {step + 1} reused {hit} tokens with {common} in common")
        ref = baseline.setdefault(case_id, row)
        if issues := compare_rows(ref, row, 0):
            raise ValueError(f"Branch {step + 1}: {', '.join(issues)}")
        hits.append(hit)
    return dict(common_tokens=common, prefix_hits=hits)


def measure(prompt, budget, k, *, cache_salt=None, expected=None):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), runner.NoRedirect())
    base = "http://127.0.0.1:8000/"
    payload = dict(model="qwen4", prompt=prompt, max_tokens=budget, temperature=0, seed=310,
                   return_token_ids=True, return_tokens_as_token_ids=True, logprobs=5,
                   stream=True, stream_options={"include_usage": True})
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    request = urllib.request.Request(base + "v1/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    before = snapshot(client)
    start = time.monotonic()
    with client.open(request, timeout=1800) as response:
        row, times = read_stream(response, prompt, budget, start, expected=expected)
    stats = delta(before, snapshot(client), k, len(row["ids"]))
    return row, {**times, **stats}


def _timing_groups(report):
    """Recompute from measured runs. Never mix prefix hits with cold requests."""
    if report["suite"] != "stream" or not isinstance(report.get("runs"), list) or not report["runs"]:
        raise ValueError("Timings require reports from tests.accuracy.stream --save")
    prompt, output = report["prompt"], report["output"]
    if report.get("retrieval"):
        output = len(report["rows"][0]["ids"])
    runs = report["runs"]
    for run in runs:
        if not {"last_token_s", "elapsed_s", "first_packet_tokens"}.issubset(run):
            raise ValueError("Missing stream timings. Use a recent client or compare without --timings")
        _check_drafts(report["k"], output, run["drafts"], run["offered"], run["accepted"], run["by_position"])
        first, hits, queries = (run[name] for name in ("first_packet_tokens", "prefix_hits", "prefix_queries"))
        if (any(type(n) is not int for n in (first, hits, queries)) or not 0 < first < output
                or not 0 <= hits <= queries <= prompt or hits == prompt):
            raise ValueError("Invalid stream packet or cache counts")
        ttft, last, elapsed, prefill, decode = (run[name] for name in
            ("ttft_s", "last_token_s", "elapsed_s", "input_tps", "decode_tps"))
        if (any(type(v) not in (int, float) or not math.isfinite(v)
                for v in (ttft, last, elapsed, prefill, decode)) or not 0 < ttft < last <= elapsed
                or not math.isclose(prefill, prompt / ttft)
                or not math.isclose(decode, (output - first) / (last - ttft))):
            raise ValueError("Invalid stream timings or inconsistent throughput")
    if any(run["prefix_hits"] for run in runs):
        if runs[0]["prefix_hits"] or any(not run["prefix_hits"] for run in runs[1:]):
            raise ValueError("Expected one cold run followed by prefix hits")
        return {"cold": runs[:1], "warm": runs[1:]}
    return {"uncached": runs}


def compare_timings(baseline, candidate):
    """Summarize only traces that already passed the paired accuracy check."""
    a, b = _timing_groups(baseline), _timing_groups(candidate)
    if a.keys() != b.keys() or len(baseline["runs"]) != len(candidate["runs"]):
        raise ValueError("Use the same cache mode and number of measured requests")
    output = len(baseline["rows"][0]["ids"])
    lines = [f"Stream {baseline['prompt']} + {output} tokens, "
             f"K={baseline['k']} -> K={candidate['k']}"]
    for name, runs in a.items():
        other = b[name]
        label = f"{name} ({len(runs)} per side, median)"
        lines.append(f"{label:32} {'baseline':>12} {'candidate':>12} {'delta':>12} {'improvement':>13}")
        for field in ("ttft_s", "input_tps", "decode_tps", "last_token_s", "elapsed_s"):
            old, new = [median(run[field] for run in sample) for sample in (runs, other)]
            gain = (new - old) / old * (100 if field.endswith("_tps") else -100) if old != new else 0.0
            lines.append(f"{field:32} {old:12.4f} {new:12.4f} {new-old:+12.4f} {gain:+12.2f}%")
        for side, sample in (("baseline", runs), ("candidate", other)):
            accepted = sum(run["accepted"] for run in sample)
            offered = sum(run["offered"] for run in sample)
            hits = [run["prefix_hits"] for run in sample]
            packets = [run["first_packet_tokens"] for run in sample]
            rate = f"{accepted}/{offered} ({accepted/offered:.2%})" if offered else "off"
            lines.append(f"{side} first packet {min(packets)}..{max(packets)} tokens, "
                         f"prefix hits {min(hits)}..{max(hits)}, MTP {rate}")
            rounds = sum(run["drafts"] for run in sample)
            if rounds:
                positions = zip(*(run["by_position"] for run in sample), strict=True)
                rates = ", ".join(f"{sum(column) / rounds:.2%}" for column in positions)
                lines.append(f"{side} accepted by position over {rounds} draft rounds: {rates}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-inference", action="store_true", required=True)
    parser.add_argument("--k", type=int, choices=range(8), required=True)
    parser.add_argument("--prompt", type=int, default=7936)
    parser.add_argument("--output", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--retrieval", action="store_true",
                        help="Find three codes in a long chat prompt and time a naturally stopped answer")
    parser.add_argument("--prefix-cache", action="store_true",
                        help="Require a cold first request and actual cache hits on every repeat")
    parser.add_argument("--prefix-page-size", type=int,
                        help="Require the maximal whole-page hit for each repeated prompt (tokens per page)")
    parser.add_argument("--prefix-branches", action="store_true",
                        help="Also check shared prefixes with different answers and cache salts")
    parser.add_argument("--save", action="store_true", help="Save one validated trace for offline comparison")
    args = parser.parse_args()
    if args.prefix_page_size is not None and (not args.prefix_cache or not 0 < args.prefix_page_size < args.prompt):
        parser.error("--prefix-page-size needs --prefix-cache and a positive page size below the prompt length")
    if args.prefix_branches and (not args.prefix_cache or args.prompt < 4096 or args.output < 8):
        parser.error("--prefix-branches needs --prefix-cache, --prompt >= 4096 and --output >= 8")
    if args.repeat < 1 + int(args.prefix_cache):
        parser.error("Need at least one request, or two with --prefix-cache")
    try:
        case = stream_case(args.prompt, args.output, retrieval=args.retrieval)
    except ValueError as exc:
        parser.error(str(exc))
    prompt, answer = build(case, runner.encode)
    if runner.running_requests() or not runner.run_case(SHORT[0])["answer_ok"]:
        raise ValueError("Need an idle server and a successful warmup")
    ref, rates = None, []
    # A fresh namespace for this group only. Don't reset a running server's
    # cache, depend on it being empty, or include the salt in any report.
    salt = secrets.token_urlsafe(32) if args.prefix_cache else None
    for i in range(args.repeat):
        row, stats = measure(prompt, args.output, args.k, cache_salt=salt, expected=answer or None)
        if args.retrieval:
            if row["finish"] != "stop" or not row["answer_ok"]:
                raise ValueError("Retrieval must stop naturally after returning all three codes in order")
            stats["format_ok"] = row["format_ok"]
        print(json.dumps(dict(run=i+1, k=args.k, prompt=len(prompt), output=len(row["ids"]),
                              prompt_sha256=row["prompt_sha256"], output_sha256=row["output_sha256"],
                              **stats), allow_nan=False), flush=True)
        if (not args.retrieval and len(row["ids"]) != args.output) or stats["decode_tps"] is None:
            raise ValueError("Need equal output lengths with multiple decode packets")
        hits = stats["prefix_hits"]
        if args.prefix_cache:
            if (not 0 < stats["prefix_queries"] <= len(prompt) or not 0 <= hits < len(prompt)
                    or bool(hits) != (i > 0)):
                raise ValueError("Expected one cold request followed by prefix cache hits")
            if args.prefix_page_size is not None and i:
                expected = _reusable_tokens(len(prompt), args.prefix_page_size)
                if hits != expected:
                    raise ValueError(f"Expected {expected} cached tokens in whole pages, observed {hits}")
        elif hits:
            raise ValueError("Unexpected prefix cache hit. Disable caching or use --prefix-cache")
        if row["max_repeat_32"] >= 4:
            raise ValueError("Repeated 32-gram. Review the continuation.")
        if ref is not None and (issues := compare_rows(ref, row, 0)):
            raise ValueError(", ".join(issues))
        ref = row
        rates.append(stats)
    if args.prefix_cache:
        summary = {}
        for name in ("ttft", "last_token", "elapsed"):
            cold = rates[0][f"{name}_s"]
            warm = median(r[f"{name}_s"] for r in rates[1:])
            summary[f"cold_{name}_s"] = cold
            summary[f"warm_median_{name}_s"] = warm
            summary[f"{name}_reduction_pct"] = 100 * (cold - warm) / cold
        if args.prefix_page_size is not None:
            summary["prefix_page_size"] = args.prefix_page_size
        if args.prefix_branches:
            summary["branches"] = check_branches(args.prompt, args.output, args.k, page_size=args.prefix_page_size)
    else:
        summary = {"median": {key: median(r[key] for r in rates)
                              for key in ("ttft_s", "last_token_s", "elapsed_s", "input_tps", "decode_tps")}}
    if args.save:
        runner.RESULTS.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = runner.RESULTS / f"stream-k{args.k}-{uuid4().hex}.json"
        report = dict(schema=2, suite="stream", profile="stream", k=args.k,
                      prompt=args.prompt, output=args.output, rows=[ref], runs=rates, **summary)
        if args.retrieval:
            report["retrieval"] = True
        with target.open("x") as f:
            json.dump(report, f, allow_nan=False)
        summary["report"] = target.name
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
