# SPDX-License-Identifier: Apache-2.0
"""All tests use local fixtures. A real HTTP request is a test failure."""
import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import __main__ as runner
from .cases import P40, SHORT, SUITES, build, cases, digest
from .checks import compare, evaluate, grade, repetition


def encode(text, chat=False):
    ids = list(map(ord, text))
    return [1, 2, *ids, 3] if chat else ids


def top():
    return {f"token_id:{i}": -i / 10 for i in range(5)}


def row(case, token=1):
    return dict(name=case.name, prompt_sha256=digest([1]), input=case.tokens or 12,
                budget=case.output, ids=[token], top=[top()], answer_ok=True,
                format_ok=None if case.kind == "station" else True,
                finish="stop", output_sha256=digest([token]))


def report(suite="basic"):
    return dict(schema=2, profile="B", suite=suite, rows=list(map(row, cases(suite))))


class Framework(unittest.TestCase):
    def setUp(self):
        blocker = patch("urllib.request.build_opener", side_effect=AssertionError("network attempted"))
        blocker.start()
        self.addCleanup(blocker.stop)

    def cli(self, *args):
        with patch.object(sys, "argv", ["accuracy", *args]), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            return runner.main()

    def test_opt_in(self):
        for suite in SUITES:
            self.assertEqual(self.cli("plan", suite), 0)
        for args in [(), ("run", "basic", "--profile", "D"),
                     ("run", "basic", "--profile", "D", "--allow-inf"),
                     ("compare", "a", "b", "--atol", "nan")]:
            with self.assertRaises(SystemExit) as caught:
                self.cli(*args)
            self.assertEqual(caught.exception.code, 2)

    def test_all_lengths(self):
        for suite in SUITES:
            for case in cases(suite):
                ids, _ = build(case, encode)
                if case.tokens:
                    self.assertEqual(len(ids), case.tokens)
                self.assertLessEqual(len(ids) + case.output, 262144)
        self.assertEqual(len(cases("retrieval")), 21)

    def test_chat_budget_and_raw_control(self):
        chat, answer = build(cases("parallel")[-2], encode)
        raw, control = build(cases("continuation")[0], encode)
        self.assertEqual(answer, control)
        self.assertEqual(len(chat), len(raw))
        self.assertEqual(chat[:2], [1, 2])
        self.assertEqual(chat[-1], 3)
        self.assertEqual(raw[0], ord("请"))
        self.assertEqual(raw[-1], ord("："))
        for offset in (512, 3968, 6349):
            self.assertEqual(chat[offset:offset+24], raw[offset:offset+24])
        for bad in (lambda s, chat: [1], lambda s, chat: [2, 1, 1, 3] if chat else [1]):
            with self.assertRaisesRegex(ValueError, "chat template"):
                build(cases("parallel")[-2], bad)

    def test_grade_whole_answer(self):
        answer = "625814,381729,946213"
        self.assertEqual(grade(answer, answer, "multi"), (True, True))
        spaced = "625814， 381729 , 946213"
        self.assertEqual(grade(spaced, answer, "multi"), (True, False))
        self.assertEqual(grade(spaced, answer, "raw"), (False, False))
        for bad in (answer + "\n" + answer, answer + "0", "625814,946213,381729",
                    "625814,\n381729,946213", "625814,381 729,946213", "答案：" + answer):
            self.assertEqual(grade(bad, answer, "multi"), (False, False))

    def test_chat_request_and_raw_control(self):
        def post(endpoint, data):
            if endpoint == "tokenize":
                if "messages" in data:
                    self.assertTrue(data["add_generation_prompt"])
                    self.assertFalse(data["chat_template_kwargs"]["enable_thinking"])
                    return {"tokens": encode(data["messages"][0]["content"], True)}
                return {"tokens": encode(data["prompt"])}
            self.assertEqual(endpoint, "v1/completions")
            self.assertFalse(data["ignore_eos"])
            self.assertNotIn("stop", data)
            self.assertEqual(len(data["prompt"]), 7936)
            self.assertEqual(data["max_tokens"], 256)
            text = "625814, 381729, 946213" if data["prompt"][0] == 1 else "625814,381729,946213\n后续"
            choice = dict(token_ids=[1], text=text, finish_reason="stop",
                          logprobs=dict(top_logprobs=[top()]))
            return dict(choices=[choice], usage=dict(prompt_tokens=7936, completion_tokens=1))

        with patch.object(runner, "post", post):
            chat = runner.run_case(cases("parallel")[-2])
            raw = runner.run_case(cases("continuation")[0])
        self.assertTrue(chat["answer_ok"])
        self.assertFalse(chat["format_ok"])
        self.assertFalse(raw["answer_ok"])
        self.assertNotEqual(chat["prompt_sha256"], raw["prompt_sha256"])

    def test_legacy_and_invalid_format(self):
        a = report()
        a["schema"] = 1
        for record in a["rows"]:
            del record["format_ok"]
        self.assertFalse(compare(a, copy.deepcopy(a), 0))
        for value in (None, "true", 1):
            b = report()
            b["rows"][0]["format_ok"] = value
            with self.assertRaisesRegex(ValueError, "format verdict"):
                evaluate(b, 0)

    def test_natural_stop_and_schema(self):
        a = report("parallel")
        r = a["rows"][-2]
        r["format_ok"] = False
        self.assertFalse(evaluate(a, 0))
        r.update(finish="length", ids=[1]*256, output_sha256=digest([1]*256), top=[top()]*256)
        self.assertIn("multi-8k: answer did not stop naturally", evaluate(a, 0))
        with self.assertRaisesRegex(ValueError, "schema"):
            compare(dict(a, schema=1), a, 0)

    def test_p40_offsets(self):
        ids, answer = build(cases("p40")[2], encode)
        text = "".join(map(chr, ids))
        for offset, tag in [(512, "青松"), (130944, "白鹭"), (260000, "红梅")]:
            self.assertTrue(text.startswith(f"\n【重要档案】{tag}", offset))
        self.assertEqual(answer, "625814,381729,946213")
        self.assertEqual(P40[0]["prompt_sha256"], P40[3]["prompt_sha256"])

    def test_wrong_p40_prompt_stops_before_generation(self):
        with patch.object(runner, "encode", encode), self.assertRaisesRegex(ValueError, "input mismatch"):
            runner.run_case(cases("p40")[0], P40[0])

    def test_truncated_usage(self):
        response = dict(choices=[dict(token_ids=[1])], usage=dict(prompt_tokens=2, completion_tokens=2))
        with patch.object(runner, "encode", return_value=[1, 2]), patch.object(runner, "post", return_value=response):
            with self.assertRaisesRegex(ValueError, "Usage"):
                runner.run_case(SHORT[0])

    def test_ignore_probability_changes_after_divergence(self):
        a = report()
        b = report()
        for source, first in [(a, 1), (b, 2)]:
            ids = [first, 3]
            source["rows"][0].update(ids=ids, output_sha256=digest(ids), top=[top(), top()])
        b["rows"][0]["top"][1]["token_id:3"] -= 1
        self.assertEqual(compare(a, b, 0), ["1/math: first token divergence at 1"])

    def test_pair(self):
        a = report()
        b = copy.deepcopy(a)
        self.assertFalse(compare(a, b, 0))
        b["rows"][0]["top"][0]["token_id:1"] -= 0.05
        self.assertIn("logprob delta", compare(a, b, 0.001)[0])
        self.assertFalse(compare(a, b, 0.1))
        b["rows"][0]["prompt_sha256"] = digest([2])
        with self.assertRaises(ValueError):
            compare(a, b, 0.1)

    def test_bad_reports(self):
        for field, value in (("top", []), ("top", [{"token_id:1": 0}]), ("ids", []),
                             ("top", [dict(top(), **{"token_id:2": float("nan")})]),
                             ("output_sha256", "bad"), ("answer_ok", "true")):
            a = report()
            a["rows"][0][field] = value
            with self.assertRaises(ValueError):
                evaluate(a, 0)
        a = report()
        a["rows"].pop()
        with self.assertRaises(ValueError):
            evaluate(a, 0)

    def test_isolation(self):
        a = report("isolation")
        self.assertEqual(evaluate(a, 0), [])
        a["rows"][2] = row(SHORT[0], 2)
        self.assertEqual(evaluate(a, 0), ["after multi-256k: first token divergence at 1"])

    def test_concurrent(self):
        from threading import Event

        service_busy = Event()
        sampled = Event()

        def fake_case(case, *, barrier=None):
            if barrier is not None:
                barrier.wait(timeout=3)
                service_busy.set()
                self.assertTrue(sampled.wait(3))
            return row(case)

        def gauge():
            if not service_busy.is_set():
                return 0
            sampled.set()
            return 4

        data = report("concurrent")
        data["rows"].clear()
        with patch.object(runner, "running_requests", side_effect=gauge), patch.object(
                runner, "run_case", side_effect=fake_case):
            runner.run_concurrent(cases("concurrent"), data)
        self.assertFalse(evaluate(data, 0))
        data["peak_running"] = 3
        self.assertIn("expected 4 requests running together, observed 3", evaluate(data, 0))
        data["rows"][6] = row(cases("concurrent")[6], 2)
        self.assertIn("copy-1: serial and concurrent token IDs differ", evaluate(data, 0))

    def test_long256(self):
        data = report("long256")
        self.assertEqual(data["rows"][3]["input"], 261888)
        self.assertFalse(evaluate(data, 0))
        data["rows"][-1] = row(SHORT[0], 2)
        self.assertEqual(evaluate(data, 0), ["after multi-256k: first token divergence at 1"])

    def test_parallel(self):
        plan = cases("parallel")
        self.assertEqual(plan[0], plan[-1])
        self.assertEqual([c.tokens for c in plan if c.tokens],
                         [255, 256, 257, 2047, 2048, 2049, 4097, 7936])
        self.assertTrue(all(c.tokens + c.output <= 9216 for c in plan))
        a = report("parallel")
        self.assertEqual(evaluate(a, 0), [])
        a["rows"][-1] = row(SHORT[0], 2)
        self.assertEqual(evaluate(a, 0), ["after multi-8k: first token divergence at 1"])
        a["rows"][-2].update(answer_ok=False, format_ok=False)
        self.assertIn("multi-8k: answer mismatch", evaluate(a, 0))

    def test_equal_runs_can_both_fail(self):
        a = report("parallel")
        a["rows"][-2].update(answer_ok=False, format_ok=False)
        self.assertEqual(compare(a, copy.deepcopy(a), 0), [
            "baseline: multi-8k: answer mismatch",
            "candidate: multi-8k: answer mismatch",
        ])

    def test_repeat(self):
        self.assertEqual(repetition([1] * 35), 4)
        self.assertEqual(repetition(list(range(100))), 1)
        a = report("retrieval")
        a["rows"][0].update(ids=[1]*35, top=[top()]*35, output_sha256=digest([1]*35))
        self.assertIn("repeated", evaluate(a, 0)[0])

    def test_end_to_end_stub(self):
        answers = iter(["42", "白鹭站", "25", "41", "白鹭站", "25"])

        def post(endpoint, data):
            if endpoint == "tokenize":
                return {"tokens": encode(data["messages"][0]["content"])}
            self.assertEqual(endpoint, "v1/completions")
            self.assertTrue(data["return_token_ids"])
            choice = dict(token_ids=[1], text=next(answers), finish_reason="stop",
                          logprobs=dict(top_logprobs=[top()]))
            return dict(choices=[choice], usage=dict(prompt_tokens=len(data["prompt"]), completion_tokens=1))

        with TemporaryDirectory(dir=Path(__file__).parent) as tmp, patch.object(runner, "post", post), \
                patch.object(runner, "RESULTS", Path(tmp)):
            for profile, code in [("B", 0), ("D", 1)]:
                self.assertEqual(self.cli("run", "basic", "--allow-inference", "--profile", profile), code)
            a, b = sorted(Path(tmp).glob("*.json"))
            self.assertNotIn("text", json.loads(a.read_text())["rows"][0])
            self.assertEqual(self.cli("compare", str(a), str(b)), 1)


class ScalarOracles(unittest.TestCase):
    def test_qsa_boundary_ties(self):
        from .reference import check_selection
        scores = [3, 2, 2, 1]
        for valid in ([0, 1], [2, 0]):
            check_selection(scores, valid, 2)
        for invalid in ([1, 2], [0, 0], [-1, 0], [0, 4]):
            with self.assertRaises(ValueError):
                check_selection(scores, invalid, 2)

    def test_hc_extremes(self):
        from .reference import hc_gate
        self.assertEqual(hc_gate([2]*4, [0]*4), 1)
        self.assertEqual(hc_gate([8, 4, 2, 2], [1000, -1000, 0, 0]), 2.5)

    def test_ple_eos_and_signed_hash(self):
        from .reference import ple_id
        self.assertEqual(ple_id([99, 0, 4], [3, 5, 7], 0, 100, 3), 15)
        self.assertEqual(ple_id([2], [2**62], 0, 100, 0), (-2**63) % 100)

    def test_gdn_rejection_restores_accepted_state(self):
        from .reference import gdn_step
        state = [0, 0]
        accepted, out = gdn_step(state, [1, 0], 1, [1, 1], 1/3, 1)
        self.assertEqual(out, 0.333251953125)
        rejected, _ = gdn_step(accepted, [0, 1], 2, [1, 1], 1, 1)
        self.assertEqual(accepted, [out, 0])
        self.assertEqual(rejected, [out, 2])
        self.assertEqual(state, [0, 0])


class OperatorChecks(unittest.TestCase):
    def test_outlier_budget_and_hard_limit(self):
        from .reference import check_values

        limits = dict(atol=0.01, rtol=0.01, max_abs=0.5, max_bad_fraction=0.25)
        expected = [10, 0, 0, 0]
        self.assertEqual(check_values([10.1, 0.5, 0, 0], expected, **limits), (1, 0.5))
        for value in (0.51, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                check_values([10, value, 0, 0], expected, **limits)
        with self.assertRaisesRegex(ValueError, "Outliers 2/4"):
            check_values([10, 0.3, 0.2, 0], expected, **limits)
        for data in ([], [1], [1] * 5):
            with self.assertRaises(ValueError):
                check_values(data, expected, **limits)

    def test_cache_isolation(self):
        from .reference import check_cache, gdn_step
        from struct import pack

        state, _ = gdn_step([1.0], [1.0], 3.0, [1.0], 0.5, 1.0)
        before = [pack("<e", x) for x in (0, 1, 7)]
        after = [before[0], pack("<e", 2), before[2]]
        limits = dict(atol=0.001, rtol=0.001, max_abs=0.1)
        check_cache(before, after, {1: state}, **limits)
        with self.assertRaisesRegex(ValueError, "Cache row 1"):
            check_cache(before, before, {1: state}, **limits)
        with self.assertRaisesRegex(ValueError, "Invalid physical row"):
            check_cache(before, after, {-1: state}, **limits)
        after[0] = pack("<e", -0.0)
        with self.assertRaisesRegex(ValueError, "Unexpected write at row 0"):
            check_cache(before, after, {1: state}, **limits)
