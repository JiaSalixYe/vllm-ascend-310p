# SPDX-License-Identifier: Apache-2.0
"""在本机比较 TP2 热态、分档切换与超长上下文。仅使用合成数据。"""

import argparse
import hashlib
import http.client
import json
import time


CASES = ("short", "code", "boundary", "cross", "medium", "long", "extended", "limit",
         "medium_decode", "long_decode")


def workload(case):
    if case == "short":
        return "请用中文写一段约300字的说明，介绍长江的基本地理特征、流经区域与水文特点。", 256
    if case == "code":
        return "用 Python 写一个完整的、带测试的汉字词频统计器，能够逐行处理很大的 UTF-8 文件，并解释代码。", 384
    if case in ("boundary", "cross"):
        repeats = 235 if case == "boundary" else 310
        return "江河湖海山川草木。" * repeats + "\n请按顺序列举中国的主要山脉，逐一说明其地理位置与气候特征。", 384
    repeats = {"medium": 500, "long": 3600, "extended": 8700, "limit": 12500}[case.removesuffix("_decode")]
    material = "这是一段用于测试长上下文首字延迟的重复材料，内容不包含任何问题，只用于填充上下文窗口。"
    ctx = "\n".join(f"[{i}] {material}" for i in range(repeats))
    if case in ("extended", "limit"):
        return "请记住测试编号是 731924。\n" + ctx + "\n\n开头的测试编号是多少？只回答六位数字。", 32
    if case.endswith("_decode"):
        # 原有长文用例只生成约六个 token，不宜用来代表持续生成速度。
        question, count = workload("short")
        return ctx + "\n\n" + question, count
    return ctx + "\n\n请只回答：长上下文测试完成。", 32


def token_count(prompt):
    """只使用本机服务的聊天模板。分词请求不计入生成首字时间。"""
    payload = dict(model="qwen4", messages=[{"role": "user", "content": prompt}],
                   chat_template_kwargs={"reasoning_effort": "off"})
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        conn.request("POST", "/tokenize", json.dumps(payload, ensure_ascii=False).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"分词失败 HTTP {resp.status}")
        result = json.loads(resp.read())
        if result["max_model_len"] < 393217:
            raise RuntimeError("本机未启用 384K 配置")
        return result["count"]
    finally:
        conn.close()


def fill_limit(prompt, target):
    # 在正文中段复制整行填充材料，不动开头的编号或末尾的问题。
    lines = prompt.splitlines(keepends=True)
    first = "".join(lines[:6001])
    rest = "".join(lines[6001:])
    delta = target - token_count(prompt)
    if not 0 <= delta <= 32768:
        raise ValueError("分词器与预期相差过大")
    if not delta:
        return prompt
    for _ in range(3):
        rows = max(0, delta // 31)
        candidate = first + lines[6000] * rows + rest
        missing = target - token_count(candidate)
        if 0 <= missing <= 128:
            break
        delta = max(0, rows * 31 + missing - 1)
    if not 0 <= missing <= 128:
        raise ValueError("无法用整行填充到窗口末尾")
    for _ in range(4):
        candidate = first + lines[6000] * rows + "江" * missing + rest
        actual = token_count(candidate)
        if actual == target:
            return candidate
        missing += target - actual
    raise ValueError("最终分词数量偏离指定长度")


def run(case):
    prompt, count = workload(case)
    if case == "limit":
        prompt = fill_limit(prompt, 393216 - count)
        print("TOKENIZED", 393216 - count, flush=True)
    payload = dict(model="qwen4", temperature=0, seed=310, stream=True,
                   stream_options={"include_usage": True}, max_tokens=count,
                   chat_template_kwargs={"reasoning_effort": "off"},
                   messages=[{"role": "user", "content": prompt}])
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=2400)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    print("START", case, time.strftime("%T"), flush=True)
    pieces, first, usage, done = [], None, None, False
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(400)!r}")
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            chunk = json.loads(raw)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    pieces.append(piece)
        end = time.perf_counter()
    finally:
        conn.close()
    if not done or first is None or not usage:
        raise RuntimeError("未收到完整的流式响应、首字或计数")
    text = "".join(pieces)
    n = usage["completion_tokens"]
    result = dict(case=case, prompt=usage["prompt_tokens"], output=n, ttft=first-start,
                  elapsed=end-start, decode=(n-1)/(end-first) if n > 1 else None,
                  sha=hashlib.sha256(text.encode()).hexdigest()[:16])
    if case in ("extended", "limit"):
        result.update(over_256k=result["prompt"] > 262144, exact=text.strip() == "731924")
    print("METRIC", json.dumps(result), flush=True)
    if case == "limit" and result["prompt"] + count != 393216:
        raise RuntimeError("实际 token 数与分词结果不一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    for case in parser.parse_args().cases:
        run(case)
