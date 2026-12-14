# SPDX-License-Identifier: Apache-2.0
"""Check the local demo from the host without using a proxy or an API key."""
import json
import time
import urllib.error
import urllib.request

base = "http://127.0.0.1:8000"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
deadline = time.monotonic() + 1800
print("Waiting up to 30 minutes for /health ...", flush=True)
while time.monotonic() < deadline:
    try:
        with client.open(base + "/health", timeout=5) as response:
            if response.status == 200:
                break
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        pass
    time.sleep(5)
else:
    raise SystemExit("Service not ready. Check docker logs qwen4-310p")

with client.open(base + "/v1/models", timeout=10) as response:
    if not any(item["id"] == "qwen4" for item in json.load(response)["data"]):
        raise SystemExit("Expected model ID qwen4")
body = dict(model="qwen4", temperature=0, max_tokens=32,
            messages=[dict(role="user", content="只回答数字，17 加 25 等于多少？")],
            chat_template_kwargs={"enable_thinking": False})
request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
with client.open(request, timeout=180) as response:
    answer = json.load(response)["choices"][0]["message"]["content"]
if not isinstance(answer, str) or answer.strip() != "42":
    raise SystemExit(f"Unexpected response: {answer!r}")
print("OK: qwen4 answered 42")
