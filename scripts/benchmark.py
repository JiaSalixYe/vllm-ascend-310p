# SPDX-License-Identifier: Apache-2.0
"""Time a local single-request stream. Use only on an idle service."""
import argparse
import json
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--prompt", type=int, default=240)
parser.add_argument("--output", type=int, default=16)
parser.add_argument("--hybrid", action="store_true", help="按 384K 的混合版窗口校验输入和输出")
args = parser.parse_args()
limit = 393216 if args.hybrid else 262144
if min(args.prompt, args.output) < 1 or args.prompt + args.output > limit:
    parser.error(f"Use positive lengths within {limit} total tokens")
data = dict(model="qwen4", prompt=[100 + i % 1000 for i in range(args.prompt)],
            temperature=0, max_tokens=args.output, ignore_eos=True, stream=True,
            stream_options={"include_usage": True})
request = urllib.request.Request("http://127.0.0.1:8000/v1/completions",
                                 json.dumps(data).encode(), {"Content-Type": "application/json"})
start = time.monotonic()
first = last = usage = None
timeout = 2400 if args.hybrid else 1800
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
    for line in response:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line[6:])
        if event.get("error"):
            raise RuntimeError(event["error"])
        if event.get("choices") and event["choices"][0].get("text"):
            last = time.monotonic()
            first = first or last
        usage = event.get("usage") or usage
if not first or not usage:
    raise SystemExit("No text or usage received")
n = usage["completion_tokens"]
print(json.dumps(dict(prompt=usage["prompt_tokens"], output=n, first_text_s=first-start,
                      approx_decode_tps=(n-1)/(last-first) if last > first else None)))
