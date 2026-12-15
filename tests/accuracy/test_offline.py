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
from .checks import compare, evaluate, repetition


def encode(text, chat=False):
    return list(map(ord, text))


def top():
    return {f"token_id:{i}": -i / 10 for i in range(5)}


def row(case, token=1):
    return dict(name=case.name, prompt_sha256=digest([1]), input=case.tokens or 12,
                budget=case.output, ids=[token], top=[top()], answer_ok=True,
                finish="stop", output_sha256=digest([token]))


def report(suite="basic"):
    return dict(schema=1, profile="B", suite=suite, rows=list(map(row, cases(suite))))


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
