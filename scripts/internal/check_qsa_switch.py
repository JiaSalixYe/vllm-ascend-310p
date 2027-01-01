# SPDX-License-Identifier: Apache-2.0
"""在一条生成的中途切换 QSA 图。仅访问本机的 384K 测试服务。"""
import argparse
import hashlib
import http.client
import json
import time

if __package__:
    from .bench_hybrid import token_count, workload
else:
    from bench_hybrid import token_count, workload


def align(limit, count):
    # 生成前三个 token 即跨界。保留开头的标记与末尾的问题，只在中间补齐。
    target = limit - 3
    prompt, _ = workload("extended")
    lines = prompt.splitlines(keepends=True)
    base = limit // 32
    first = "".join(lines[:base // 2])
    last = "".join(lines[base // 2:base] + lines[-2:])
    row = lines[base]
    missing = target - count(first + last)
    if not 0 <= missing <= limit // 4:
        raise ValueError("基础输入超出预期范围")
    repeats = missing // 31
    for _ in range(4):
        body = first + row * repeats
        gap = target - count(body + last)
        if 0 <= gap <= 128:
            break
        repeats = max(0, repeats + gap // 31)
    if not 0 <= gap <= 128:
        raise ValueError("不能用整行填充至边界")
    for _ in range(4):
        text = body + "江" * gap + last
        delta = target - count(text)
        if not delta:
            return text
        gap += delta
        if not 0 <= gap <= 256:
            break
    raise ValueError("分词长度偏离边界")


def measure(limit):
    prompt = align(limit, token_count)
    body = json.dumps(dict(model="qwen4", temperature=0, seed=310, max_tokens=32,
                           chat_template_kwargs={"reasoning_effort": "off"},
                           messages=[{"role": "user", "content": prompt}]), ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=2400)
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"本机服务 HTTP {resp.status}")
        data = json.loads(resp.read())
    finally:
        conn.close()
    elapsed = time.perf_counter() - start
    choice, = data["choices"]
    text = (choice["message"].get("content") or "").strip()
    n, m = data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"]
    # 至少在边界后还有一次完整的两行验证机会。
    crossed = n == limit - 3 and n + m >= limit + 3
    exact = text == "731924" and choice["finish_reason"] == "stop"
    print(json.dumps(dict(limit=limit, prompt=n, output=m, crossed=crossed, exact=exact,
                          request_sha=hashlib.sha256(body).hexdigest(), elapsed=elapsed)), flush=True)
    return crossed and exact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limits", nargs="+", type=int, choices=(16384, 65536, 131072))
    args = parser.parse_args()
    results = [measure(limit) for limit in args.limits]
    raise SystemExit(0 if all(results) else 1)
