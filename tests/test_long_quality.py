# SPDX-License-Identifier: Apache-2.0
"""离线测试长图精度闸门。使用模拟响应，禁止向推理服务发送请求。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from scripts.internal import check_long_quality as q


def fixture(case, answer=None, finish="stop"):
    _, lo, hi, expected = q.CASES[case]
    message = {"content": expected if answer is None else answer, "reasoning_content": "不应泄露此字段"}
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": (lo + hi) // 2, "completion_tokens": 9}}


def mock_server(data, status=200):
    reply = Mock(status=status)
    reply.read.return_value = json.dumps(data).encode()
    return reply


def collect(case, *args):
    with patch.object(q.http.client, "HTTPConnection") as factory:
        factory.return_value.getresponse.return_value = mock_server(fixture(case, *args))
        return q.measure(case)


def wrapped(rows):
    return "\n".join(["2026-12-31T11:40:00+08:00", *(json.dumps(r) for r in rows), "RESULT=0"])


class LongQualityTest(unittest.TestCase):
    def test_cases_and_local_request(self):
        expected = {"single": "738192", "logic": str(12 + 5), "code": str(11 * 2 + 4),
                    "multi": "615208,907431,284650", "far": "289417,746025,513802"}
        self.assertEqual(len(q.SUITES["quick"]), 4)
        self.assertEqual(q.SUITES["extended"], ("far",))
        for key, result in expected.items():
            with self.subTest(case=key), patch.object(q.http.client, "HTTPConnection") as factory:
                conn = factory.return_value
                conn.getresponse.return_value = mock_server(fixture(key))
                row = q.measure(key)
                factory.assert_called_once_with("127.0.0.1", 8000, timeout=1200)
                conn.close.assert_called_once()
                method, endpoint, body, _ = conn.request.call_args.args
                self.assertEqual((method, endpoint), ("POST", "/v1/chat/completions"))
                packet = json.loads(body)
                self.assertEqual((packet["model"], packet["seed"], packet["temperature"]), ("qwen4", 310, 0))
                self.assertEqual(packet["chat_template_kwargs"]["reasoning_effort"], "off")
                self.assertLessEqual(packet["max_tokens"], 64)
                self.assertTrue(row["ok"] and row["strict"])
                self.assertEqual(row["sha"], q.digest(result))
                self.assertEqual(row["input_sha"], q.digest(body.decode()))
                self.assertNotIn("不应泄露", json.dumps(row, ensure_ascii=False))
                if key in ("multi", "far"):
                    b, c, a = result.split(",")
                    text = packet["messages"][0]["content"]
                    self.assertLess(text.index(a), text.index(b))
                    self.assertLess(text.index(b), text.index(c))

    def test_score_is_conservative(self):
        self.assertEqual(q.score("logic", " **17**\n", "stop"), (True, False))
        self.assertEqual(q.score("multi", "615208， 907431, 284650", "stop"), (True, False))
        for case, text, finish in (("code", "26", "length"), ("logic", "17 或 18", "stop"),
                                   ("multi", "284650,615208,907431", "stop"), ("single", "", "stop")):
            self.assertEqual(q.score(case, text, finish), (False, False))
        self.assertFalse(collect("logic", "")["ok"])

    def test_malformed_logs(self):
        valid = collect("far")
        bad_rows = [(), (collect("single"),), (valid, valid)]
        for field, bad in (("prompt", 4500), ("output", 65), ("output", True), ("ok", 1),
                           ("finish", "length"), ("sha", "xyz"), ("input_sha", "x")):
            bad_rows.append((dict(valid, **{field: bad}),))
        for rows in bad_rows:
            with patch.object(Path, "read_text", return_value=wrapped(rows)), self.assertRaises(ValueError):
                q.read_log(Path("mock"))
        with patch.object(Path, "read_text", return_value=wrapped([valid]) + "\nRESULT=1"):
            with self.assertRaises(ValueError):
                q.read_log(Path("mock"))

    def test_regression_even_if_scores_cancel(self):
        rows = [collect(case) for case in q.SUITES["quick"]]
        before = {row["case"]: row for row in rows}
        self.assertEqual(q.compare(before, before)[1], 0)
        changed = dict(before, logic=collect("logic", "17\n"))
        report, code = q.compare(before, changed)
        self.assertEqual((report["changed"]["sha"], code), (["logic"], 3))
        report, code = q.compare(before, dict(before, code=collect("code", "**26**")))
        self.assertEqual((report["format_lost"], code), (["code"], 1))
        report, code = q.compare(dict(before, code=collect("code", "12")),
                                 dict(before, logic=collect("logic", "17", "length")))
        self.assertEqual((report["correct"], report["lost"], code), ([3, 3], ["logic"], 1))
        self.assertEqual(report["truncated"], ["logic"])
        with self.assertRaises(ValueError):
            q.compare(before, dict(before, logic=dict(before["logic"], prompt=5300)))

    def test_cli_jsonl_and_compare(self):
        stdout = StringIO()
        with patch.object(q.http.client, "HTTPConnection") as factory, patch.object(sys, "argv", ["cmd"]), \
                redirect_stdout(stdout):
            factory.return_value.getresponse.side_effect = [mock_server(fixture(c)) for c in q.SUITES["quick"]]
            self.assertEqual(q.main(), 0)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([row["case"] for row in rows], list(q.SUITES["quick"]))
        output = StringIO()
        with patch.object(Path, "read_text", return_value=wrapped(rows)), \
                patch.object(sys, "argv", ["cmd", "--compare", "a.log", "b.log"]), redirect_stdout(output):
            self.assertEqual(q.main(), 0)
        self.assertEqual(json.loads(output.getvalue())["correct"], [4, 4])

    def test_bad_http_fails_closed(self):
        stderr, stdout = StringIO(), StringIO()
        with patch.object(q.http.client, "HTTPConnection") as factory, patch.object(sys, "argv", ["cmd"]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            factory.return_value.getresponse.return_value = mock_server(fixture("single"), 500)
            self.assertEqual(q.main(), 2)
            factory.return_value.close.assert_called_once()
        self.assertFalse(stdout.getvalue())
        self.assertNotIn("不应泄露", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
