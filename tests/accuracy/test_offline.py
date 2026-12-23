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
from . import stream
from .cases import P40, SHORT, SUITES, build, cases, digest
from .checks import compare, evaluate, grade, repetition
from .integer import extract_integer, verdict


def encode(text, chat=False):
    ids = list(map(ord, text))
    return [1, 2, *ids, 3] if chat else ids


def top(n=5):
    return {f"token_id:{i}": -i / 10 for i in range(n)}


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

    def test_ple_natural_prompt_passes(self):
        from . import ple

        one = row(SHORT[0])
        measured = dict(one, ids=[1, 2] * 64, output_sha256=digest([1, 2] * 64),
                        top=[top()] * 128, budget=128, finish="length", max_repeat_32=1)
        timing = dict(decode_tps=63.5, ttft_s=1, last_token_s=3, first_packet_tokens=1,
                      accepted=50, offered=78, prefix_hits=0)
        with patch.object(runner, "running_requests", return_value=0), \
                patch.object(runner, "run_case", return_value=one), \
                patch.object(runner, "encode", side_effect=encode), \
                patch.object(ple, "measure", return_value=(measured, timing)) as measure:
            report = ple.run(1)
            self.assertEqual(measure.call_count, 12)
            self.assertEqual(report["decode_tps"], 63.5)
            self.assertEqual(report["passes"][0]["accepted"], 300)
            self.assertEqual(report["passes"][1]["offered"], 468)
            measure.return_value = measured, dict(timing, prefix_hits=1)
            with self.assertRaisesRegex(ValueError, "cache hit"):
                ple.run(1)
            changed = dict(measured, top=[dict(top(), **{"token_id:1": -0.25})] * 128)
            measure.side_effect = [(measured, timing)] * 6 + [(changed, timing)]
            with self.assertRaisesRegex(ValueError, "changed on repeat"):
                ple.run(1)

    def test_ple_requires_opt_in(self):
        from . import ple

        with patch.object(sys, "argv", ["ple", "--k", "1"]), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as error:
            ple.main()
        self.assertEqual(error.exception.code, 2)

    def test_stream_opt_in(self):
        for args in (["--k", "2"], ["--allow-inference"], ["--allow-inference", "--k", "8"]):
            with patch.object(sys, "argv", ["stream", *args]), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                stream.main()

    def test_stream_report(self):
        trace = dict(row(stream.stream_case(6, 2)), ids=[1, 2], top=[top(), top()],
                     prompt_sha256=digest([8] * 6), output_sha256=digest([1, 2]),
                     max_repeat_32=0, finish="length")
        times = dict(ttft_s=0.3, last_token_s=0.4, elapsed_s=0.5, input_tps=20, decode_tps=10, prefix_hits=0)
        cmd = ["stream", "--allow-inference", "--prompt", "6", "--output", "2", "--k", "2", "--repeat", "2"]
        with TemporaryDirectory() as d, patch.object(runner, "RESULTS", Path(d)), \
                patch.object(runner, "running_requests", return_value=0), \
                patch.object(runner, "run_case", return_value={"answer_ok": True}), \
                patch.object(stream, "build", return_value=([8] * 6, "")), \
                patch.object(stream, "measure", return_value=(trace, times)) as measure, \
                patch.object(sys, "argv", cmd), redirect_stdout(io.StringIO()) as output:
            stream.main()
            self.assertFalse(list(Path(d).iterdir()))
            cmd.append("--save")
            stream.main()
            file, = Path(d).iterdir()
            self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["report"], file.name)
            saved = json.loads(file.read_text())
            self.assertEqual(saved["runs"], [times, times])
            self.assertEqual(saved["median"]["elapsed_s"], 0.5)
            self.assertEqual(saved["median"]["last_token_s"], 0.4)
            self.assertFalse(compare(saved, {**saved, "k": 3}, 0))
            change = copy.deepcopy(saved)
            change["rows"][0]["top"][1]["token_id:0"] = -0.03
            self.assertIn("1/stream: top logprob delta 0.03 at 2", compare(saved, change, 0.001))
            for n in (-1, 0, 7, True, 262144):
                with self.assertRaises(ValueError):
                    evaluate({**saved, "prompt": n}, 0)
            measure.side_effect = [(trace, times), (change["rows"][0], times)]
            with self.assertRaisesRegex(ValueError, "top logprob"):
                stream.main()
            self.assertEqual(list(Path(d).iterdir()), [file])

    def timing_pair(self):
        trace = dict(row(stream.stream_case(8, 4)), ids=[1, 2, 3, 4], top=[top()] * 4,
                     prompt_sha256=digest([8] * 8), output_sha256=digest([1, 2, 3, 4]),
                     max_repeat_32=0, finish="length")
        old = dict(ttft_s=2, last_token_s=5, elapsed_s=6, input_tps=4, decode_tps=1,
                   first_packet_tokens=1, prefix_hits=0, prefix_queries=0,
                   drafts=0, offered=0, accepted=0, by_position=[])
        new = dict(old, ttft_s=1, last_token_s=2, elapsed_s=3, input_tps=8, decode_tps=2,
                   first_packet_tokens=2, drafts=2, offered=4, accepted=2, by_position=[1, 1])
        a = dict(schema=2, suite="stream", profile="stream", rows=[trace], k=0,
                 prompt=8, output=4, runs=[old.copy() for _ in range(3)])
        b = dict(a, k=2, rows=[copy.deepcopy(trace)], runs=[new.copy() for _ in range(3)])
        return a, b

    def test_offline_timing_comparison(self):
        a, b = self.timing_pair()
        b["median"] = {"decode_tps": 1234}  # Recalculate from the recorded packets.
        b["runs"][1]["elapsed_s"] = 20
        with TemporaryDirectory() as d:
            base, trial = Path(d) / "base", Path(d) / "trial"
            base.write_text(json.dumps(a))
            for changed in (False, True):
                if changed:
                    b["rows"][0]["top"][0]["token_id:3"] -= 0.03
                trial.write_text(json.dumps(b))
                cmd = ["accuracy", "compare", str(base), str(trial), "--timings"]
                with patch.object(sys, "argv", cmd), redirect_stdout(io.StringIO()) as out, \
                        redirect_stderr(io.StringIO()):
                    self.assertEqual(runner.main(), int(changed))
                if changed:
                    self.assertNotIn("decode_tps", out.getvalue())
                else:
                    self.assertIn("K=0 -> K=2", out.getvalue())
                    self.assertRegex(out.getvalue(), r"decode_tps +1.0000 +2.0000 +\+1.0000 +\+100.00%")
                    self.assertRegex(out.getvalue(), r"elapsed_s +6.0000 +3.0000 +-3.0000 +\+50.00%")
                    self.assertIn("MTP 6/12 (50.00%)", out.getvalue())

    def test_timing_weights_positions_by_draft_rounds(self):
        a, b = self.timing_pair()
        b["runs"][0].update(drafts=1, offered=2, accepted=1, by_position=[1, 0])
        b["runs"][2]["accepted_per_round"] = [0.0, 0.0]  # Ignore derived summaries.
        text = stream.compare_timings(a, b)
        self.assertIn("candidate accepted by position over 5 draft rounds: 60.00%, 40.00%", text)
        self.assertNotIn("baseline accepted by position", text)

    def test_offline_timing_cache_groups(self):
        a, b = self.timing_pair()
        for report in (a, b):
            for i, run in enumerate(report["runs"]):
                run.update(prefix_hits=4 if i else 0, prefix_queries=8)
        text = stream.compare_timings(a, b)
        self.assertIn("cold (1 per side", text)
        self.assertIn("warm (2 per side", text)
        for i in (1, 2):
            b["runs"][i]["prefix_hits"] = 0
            with self.assertRaises(ValueError):
                stream.compare_timings(a, b)

    def test_offline_timing_report_validation(self):
        a, b = self.timing_pair()
        for key, value in (("last_token_s", 0), ("elapsed_s", 1), ("ttft_s", float("nan")),
                           ("first_packet_tokens", 3), ("input_tps", 1), ("decode_tps", -1),
                           ("accepted", -1), ("by_position", [1]), ("prefix_hits", 9)):
            with self.subTest(key=key), patch.dict(b["runs"][0], {key: value}), self.assertRaises(ValueError):
                stream.compare_timings(a, b)
        for invalid in (dict(b, runs=b["runs"][:1]), report(), dict(b, k=True)):
            with self.assertRaises(ValueError):
                stream.compare_timings(a, invalid)
        del b["runs"][0]["elapsed_s"]
        with self.assertRaisesRegex(ValueError, "without --timings"):
            stream.compare_timings(a, b)
        self.assertEqual(compare(a, b, 0), [])

    def test_stream_cache(self):
        trace = dict(row(stream.stream_case(6, 2)), ids=[1, 2], top=[top(), top()],
                     prompt_sha256=digest([8] * 6), output_sha256=digest([1, 2]),
                     max_repeat_32=0, finish="length")
        cold = dict(ttft_s=1, last_token_s=1.5, elapsed_s=2, input_tps=6, decode_tps=10,
                    prefix_hits=0, prefix_queries=6)
        hot = dict(cold, ttft_s=0.25, last_token_s=0.75, elapsed_s=1, input_tps=24, prefix_hits=4)
        cmd = ["stream", "--allow-inference", "--prompt", "6", "--output", "2", "--k", "0", "--prefix-cache"]
        with TemporaryDirectory() as d, patch.object(runner, "RESULTS", Path(d)), \
                patch.object(runner, "running_requests", return_value=0), \
                patch.object(runner, "run_case", return_value={"answer_ok": True}), \
                patch.object(stream, "build", return_value=([8] * 6, "")), \
                patch.object(stream, "measure") as measure, patch.object(sys, "argv", cmd), \
                redirect_stdout(io.StringIO()) as output:
            for first, second in ((hot, hot), (cold, cold), (cold, dict(hot, prefix_hits=6)),
                                  (dict(cold, prefix_queries=0), hot)):
                measure.side_effect = [(trace, first), (trace, second)]
                with self.assertRaisesRegex(ValueError, "cold request"):
                    stream.main()
            cmd.extend(["--prefix-page-size", "2"])
            measure.side_effect = [(trace, cold), (trace, dict(hot, prefix_hits=2))]
            with self.assertRaisesRegex(ValueError, "Expected 4 cached tokens"):
                stream.main()
            cmd.append("--save")
            measure.reset_mock()
            measure.side_effect = [(trace, cold), (trace, hot), (trace, dict(hot, ttft_s=0.5, elapsed_s=4))]
            stream.main()
            salts = {args.kwargs["cache_salt"] for args in measure.call_args_list}
            salt, = salts
            self.assertTrue(salt)
            file, = Path(d).iterdir()
            self.assertNotIn(salt, file.read_text() + output.getvalue())
            saved = json.loads(file.read_text())
            self.assertEqual(saved["prefix_page_size"], 2)
            self.assertEqual(saved["ttft_reduction_pct"], 62.5)
            self.assertEqual(saved["last_token_reduction_pct"], 50)
            self.assertEqual(saved["warm_median_elapsed_s"], 2.5)
            self.assertEqual(saved["elapsed_reduction_pct"], -25)
            cmd.remove("--prefix-cache")
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                stream.main()
            page_arg = cmd.index("--prefix-page-size")
            del cmd[page_arg:page_arg + 2]
            measure.side_effect = [(trace, cold), (trace, hot)]
            with self.assertRaisesRegex(ValueError, "Unexpected prefix"):
                stream.main()

    def test_retrieval_stream(self):
        def packet(ids, text, reason=None):
            choice = dict(token_ids=ids, text=text, logprobs=dict(top_logprobs=[top() for _ in ids]),
                          finish_reason=reason)
            return b"data: " + json.dumps(dict(choices=[choice])).encode()

        answer = "625814,381729,946213"
        prompt = [8] * 7936
        for suffix, ok, exact in (("381729,946213", True, True), (" 381729, 946213", True, False),
                                  ("946213,381729", False, False)):
            lines = [packet([1, 2], "625814,"), packet([3, 4], suffix, "stop"),
                     b'data: {"usage":{"prompt_tokens":7936,"completion_tokens":4}}', b"data: [DONE]"]
            with patch.object(stream.time, "monotonic", side_effect=[2, 4, 5, 6]):
                trace, stats = stream.read_stream(lines, prompt, 256, 0, expected=answer)
            self.assertEqual((trace["answer_ok"], trace["format_ok"]), (ok, exact))
            self.assertNotIn(suffix, json.dumps(trace))
            self.assertEqual(stats["decode_tps"], 1)
            report = dict(suite="stream", schema=2, prompt=7936, output=256, retrieval=True, rows=[trace])
            self.assertEqual(bool(evaluate(report, 0)), not ok)

    def test_retrieval_report(self):
        cmd = ["stream", "--allow-inference", "--retrieval", "--k", "0", "--save", "--repeat", "1"]
        case = stream.stream_case(7936, 256, retrieval=True)
        trace = dict(row(case), ids=[1, 2], top=[top(), top()], output_sha256=digest([1, 2]),
                     max_repeat_32=0, finish="stop", format_ok=False)
        stats = dict(ttft_s=2, last_token_s=3, elapsed_s=4, input_tps=3968, decode_tps=1,
                     first_packet_tokens=1, prefix_hits=0, prefix_queries=0,
                     drafts=0, offered=0, accepted=0, by_position=[])
        with TemporaryDirectory() as d, patch.object(runner, "RESULTS", Path(d)), \
                patch.object(runner, "running_requests", return_value=0), \
                patch.object(runner, "run_case", return_value={"answer_ok": True}), \
                patch.object(runner, "encode", side_effect=encode), \
                patch.object(stream, "measure", return_value=(trace, stats)) as measure, \
                patch.object(sys, "argv", cmd), redirect_stdout(io.StringIO()):
            stream.main()
            self.assertEqual(measure.call_args.kwargs["expected"], "625814,381729,946213")
            file, = Path(d).iterdir()
            saved = json.loads(file.read_text())
            self.assertFalse(evaluate(saved, 0))
            self.assertIn("7936 + 2 tokens", stream.compare_timings(saved, saved))
            for invalid in (dict(finish="length"), dict(answer_ok=False)):
                measure.return_value = dict(trace, **invalid), stats
                with self.assertRaisesRegex(ValueError, "three codes"):
                    stream.main()
            self.assertEqual(list(Path(d).iterdir()), [file])
        for args in [(4095, 256), (65280, 16), (262143, 32)]:
            with self.assertRaises(ValueError):
                stream.stream_case(*args, retrieval=True)

    def test_prefix_page_edges(self):
        for page in (256, 384, 640, 768, 1152, 1536, 2304):
            for delta in (-1, 0, 1):
                expected = page if delta <= 0 else 2 * page
                self.assertEqual(stream._reusable_tokens(2 * page + delta, page), expected)

    def test_prefix_branches(self):
        def snapshots(hits):
            current = dict(generation_tokens=0, prefix_cache_hits=0, prefix_cache_queries=0)
            for n in hits:
                yield current.copy()
                current["generation_tokens"] += 1
                current["prefix_cache_hits"] += n
                current["prefix_cache_queries"] += 7936
                yield current.copy()

        def reply(_, payload):
            if payload["max_tokens"] == 1:
                primes.append((payload["cache_salt"], payload["prompt"]))
                return dict(choices=[dict(token_ids=[1], finish_reason="length")],
                            usage=dict(prompt_tokens=len(payload["prompt"]), completion_tokens=1))
            codes = ["358924", "358924", "671239", "671239", "671239", "358924"]
            salts.append(payload["cache_salt"])
            token = int(codes[len(salts) - 1] == codes[0])
            choice = dict(text=codes[len(salts) - 1], token_ids=[token],
                          logprobs={"top_logprobs": [top(10)]}, finish_reason="stop")
            return dict(choices=[choice], usage=dict(prompt_tokens=7936, completion_tokens=1))

        expected = [0, 6912, 3456, 0, 6912, 3456]
        with patch.object(runner, "encode", side_effect=encode), patch.object(runner, "post", side_effect=reply), \
                patch("urllib.request.build_opener", return_value=object()):
            salts, primes = [], []
            with patch.object(stream, "snapshot", side_effect=snapshots(expected)):
                summary = stream.check_branches(7936, 32, 0, page_size=1152)
            self.assertEqual(summary["prefix_hits"], expected)
            self.assertGreater(summary["common_tokens"], 3968)
            a, b = salts[0], salts[3]
            self.assertNotEqual(a, b)
            self.assertEqual(salts, [a, a, a, b, b, b])
            self.assertEqual([x for x, _ in primes], [a, b])
            self.assertEqual(primes[0][1], primes[1][1])
            self.assertEqual(len(primes[0][1]), summary["common_tokens"])
            self.assertFalse(any(value in str(summary) for value in salts))
            # These hits meet the loose range check but violate whole-page
            # accounting or miss a reusable page on an identical prompt.
            for pos, invalid in ((1, 6911), (1, 5760), (2, 3455), (5, 3457)):
                salts = []
                hits = expected.copy()
                hits[pos] = invalid
                with patch.object(stream, "snapshot", side_effect=snapshots(hits)), self.assertRaisesRegex(
                    ValueError, "reused"
                ):
                    stream.check_branches(7936, 32, 0, page_size=1152)
            for pos, invalid in ((0, 1152), (1, 3456), (2, 0), (2, 4608), (3, 1152), (4, 3456), (5, 7936)):
                salts = []
                hits = expected.copy()
                hits[pos] = invalid
                with patch.object(stream, "snapshot", side_effect=snapshots(hits)), self.assertRaisesRegex(
                    ValueError, "reused"
                ):
                    stream.check_branches(7936, 32, 0)

    def test_stream_counter_delta(self):
        prefix = 'vllm:spec_decode_num_'
        lines = ['vllm:num_requests_running{engine="0"} 0',
                 'vllm:num_requests_waiting{engine="0"} 0',
                 'vllm:generation_tokens_total{engine="0"} 100.0',
                 'vllm:prefix_cache_hits_total{engine="0"} 7.0',
                 'vllm:prefix_cache_queries_total{engine="0"} 28.0']
        a = stream.counters(lines)
        b = {**a, "generation_tokens": 110}
        self.assertEqual(stream.delta(a, b, 0, 10)["accepted_per_round"], [])
        for metric in ["drafts", "draft_tokens", "accepted_tokens"]:
            lines.append(prefix + metric + '_total{engine="0"} 20')
        for i in (2, 0, 1):
            lines.append(prefix + 'accepted_tokens_per_pos_total{engine="0",position="' + str(i) + '"} 3')
        a = stream.counters(lines)
        b = dict(a, generation_tokens=110, drafts=24, draft_tokens=32, accepted_tokens=26,
                 pos0=6, pos1=5, pos2=4, prefix_cache_hits=1031, prefix_cache_queries=2077)
        stats = stream.delta(a, b, 3, 10)
        self.assertEqual(stats["accepted_per_round"], [0.75, 0.5, 0.25])
        self.assertEqual(stats["prefix_hits"], 1024)
        self.assertEqual(stats["prefix_queries"], 2049)
        for name in ("prefix_cache_hits", "prefix_cache_queries", "generation_tokens",
                     "accepted_tokens", "drafts", "draft_tokens"):
            left, right = a.copy(), b.copy()
            del left[name], right[name]
            with self.assertRaisesRegex(ValueError, "Missing"):
                stream.delta(left, right, 3, 10)
        for bad in (dict(b, pos0=3, pos2=7), dict(b, pos1=6), dict(b, generation_tokens=111),
                    dict(b, draft_tokens=19), dict(b, draft_tokens=26), dict(b, drafts=20), dict(b, pos3=3),
                    dict(b, prefix_cache_queries=1051)):
            with self.assertRaises(ValueError):
                stream.delta(a, bad, 3, 10)
        for bad in (lines + [lines[1]], lines[1:], lines + [prefix+'drafts_total{} -1']):
            with self.assertRaises(ValueError):
                stream.counters(bad)

    def test_stream_uses_token_packets(self):
        def packet(ids, reason=None):
            choice = dict(token_ids=ids, logprobs=dict(top_logprobs=[top() for _ in ids]),
                          finish_reason=reason)
            return b"data: " + json.dumps(dict(choices=[choice])).encode()
        lines = [packet([]), packet([1, 2]), packet([3, 4, 1], "length"),
                 b'data: {"usage":{"prompt_tokens":4,"completion_tokens":5}}', b"data: [DONE]"]
        with patch.object(stream.time, "monotonic", side_effect=[4, 5, 7, 10, 11]):
            r, times = stream.read_stream(lines, [1, 2, 3, 4], 5, 3)
        self.assertEqual(r["ids"], [1, 2, 3, 4, 1])
        self.assertEqual(times, dict(ttft_s=2, last_token_s=4, elapsed_s=8, first_packet_tokens=2,
                                     input_tps=2, decode_tps=1.5))
        for clock in ([3, 3, 4, 5, 6], [3, 5, 4, 6, 7], [4, 5, 7, 8, 6]):
            with patch.object(stream.time, "monotonic", side_effect=clock), self.assertRaisesRegex(ValueError, "timing"):
                stream.read_stream(lines, [1, 2, 3, 4], 5, 3)
        for broken in (lines[:-1], lines[:3] + lines[-1:], lines[2:], [b'data: {"error":"broken"}']):
            with self.assertRaises(ValueError):
                stream.read_stream(broken, [1, 2, 3, 4], 5, 3)

    def test_stream_rejects_mixed_responses_before_accepting_counts(self):
        def event(*choices):
            return b"data: " + json.dumps(dict(choices=choices)).encode()

        choice = dict(index=0, prompt_token_ids=[7, 8], token_ids=[1],
                      logprobs=dict(top_logprobs=[top()]), finish_reason="length")
        tail = [b'data: {"usage":{"prompt_tokens":2,"completion_tokens":1}}', b"data: [DONE]"]
        stream.read_stream([event(choice), *tail], [7, 8], 1, 0)
        for packets in ([event(dict(choice, index=1))], [event(dict(choice, prompt_token_ids=[8, 7]))],
                        [event({}, choice)], [event(choice), event({})],
                        [event(dict(choice, logprobs=dict(top_logprobs=[])))]):
            with self.assertRaises(ValueError):
                stream.read_stream([*packets, *tail], [7, 8], 1, 0)

    def test_prefix_warmup_requires_one_token_and_the_sent_input(self):
        choice = dict(token_ids=[5], prompt_token_ids=[2, 3], finish_reason="length")
        for bad in (dict(choice, token_ids=[5, 6]), dict(choice, prompt_token_ids=[2, 4]),
                    dict(choice, finish_reason=None)):
            response = dict(choices=[bad], usage=dict(prompt_tokens=2, completion_tokens=1))
            with patch.object(runner, "post", return_value=response), self.assertRaises(ValueError):
                stream._prime_prefix([2, 3], "example")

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

    def test_objective(self):
        plan = cases("objective")
        self.assertEqual(len(plan), 72)
        self.assertEqual(len(set(plan)), 66)
        self.assertTrue(all(case.uses_chat and case.expected.isdecimal() for case in plan))
        self.assertEqual(plan[5::6][:6], plan[5::6][6:])
        self.assertEqual([case.expected for case in plan[:6]], ["20", "20", "134811", "11", "17", "10"])
        data = report("objective")
        for item in data["rows"]:
            item["value_ok"] = True
        self.assertEqual(evaluate(data, 0), [])
        data["rows"][-1]["top"][0]["token_id:0"] = -1
        self.assertIn("repeat python-list-5", evaluate(data, 0)[0])
        data["rows"][0].update(answer_ok=False, format_ok=False)
        self.assertIn("correct number, unexpected format", evaluate(data, 0)[0])
        data["rows"][1]["value_ok"] = False
        with self.assertRaises(ValueError):
            evaluate(data, 0)

    def test_objective_pairs_report_gains_and_losses_even_on_failure(self):
        a = report("objective")
        for entry in a["rows"]:
            entry["value_ok"] = True
        b = copy.deepcopy(a)
        for rep, i in ((a, 0), (a, 5), (a, 41), (b, 3)):
            rep["rows"][i].update(answer_ok=False, format_ok=False, value_ok=i == 0)
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("a", "b")]
            for path, data in zip(paths, [a, b], strict=True):
                path.write_text(json.dumps(data))
            cmd = ["accuracy", "compare", *map(str, paths), "--atol", "0"]
            with patch.object(sys, "argv", cmd), redirect_stdout(io.StringIO()) as out, \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(), 1)
        self.assertIn("Paired objective questions 66, repeat checks 6", out.getvalue())
        self.assertIn("Exact answer 64/66 -> 65/66, gained 2, lost 1", out.getvalue())
        self.assertIn("Correct integer 65/66 -> 65/66, gained 1, lost 1", out.getvalue())

    def test_objective_sign_and_format(self):
        case = cases("objective")[0]
        for text, strict, numeric in (("20", True, True), ("答案是 20", False, True),
                                      ("-20", False, False), ("20 或 30", False, False)):
            item = dict(text=text, token_ids=[1], finish_reason="stop", logprobs={"top_logprobs": [top()]})
            reply = dict(choices=[item], usage=dict(prompt_tokens=2, completion_tokens=1))
            with patch.object(runner, "encode", return_value=[7, 8]), patch.object(runner, "post", return_value=reply):
                result = runner.run_case(case)
            self.assertEqual((result["answer_ok"], result["value_ok"]), (strict, numeric))

    def test_integer_equations_and_conflicts(self):
        for text, number in (("20 - 9 = **11**", "11"), ("最长为99秒，最短为18秒，99 − 18 = **81**", "81"),
                             ("88 + 21 - 11 = 98\n\n98", "98"), ("53+27-6=74", "74"), ("2−5=−3", "-3")):
            self.assertEqual(extract_integer(text, "stop"), (number, "equation"))
        for text in ("答案是 20", "**20**", "Answer: 20."):
            self.assertTrue(verdict(text, "20", "stop")["final_ok"])
        for text in ("2 + 3 = 20", "2 + 3 = 5\n20", "20 或 30", "不是20", "**20", "20.5",
                     "2e1", "20%", "5*4=20", "1/0=20", "最长为30秒，最短为9秒，29-9=20",
                     "20\n不对", "答案是 -20", "__import__('os')=20", "2+3=**5** 或 20"):
            self.assertFalse(verdict(text, "20", "stop")["final_ok"], text)
        self.assertEqual(extract_integer("20", "length"), (None, "truncated"))

    def test_objective_extra_and_verdict_validation(self):
        holdout = cases("objective-extra")
        self.assertEqual(len(holdout), 192)
        self.assertEqual(len({c.question for c in holdout + cases("objective")}), 258)
        self.assertEqual(holdout, cases("objective-extra"))
        for suite in ("objective", "objective-extra"):
            data = report(suite)
            data["schema"] = 3
            for item, case in zip(data["rows"], cases(suite), strict=True):
                item.update(value_ok=True, **verdict(case.expected, case.expected, "stop"))
            self.assertEqual(evaluate(data, 0), [])
            item = data["rows"][0]
            answer = cases(suite)[0].expected
            item.update(answer_ok=False, format_ok=False, value_ok=False,
                        **verdict(f"{answer} + 0 = {answer}", answer, "stop"))
            self.assertIn("correct final integer, unexpected format", evaluate(data, 0)[0])
            item["final_ok"] = False
            with self.assertRaises(ValueError):
                evaluate(data, 0)

    def test_integer_reasoning_does_not_score_working(self):
        case = cases("objective", "low")[0]
        self.assertEqual(case.output, 512)
        self.assertEqual(cases("objective")[0].output, 40)
        with self.assertRaises(ValueError):
            cases("basic", "low")
        with self.assertRaisesRegex(ValueError, "effort mismatch"):
            compare(report("objective"), dict(report("objective"), reasoning_effort="low"), 0)

        def run(text, stop="stop"):
            item = dict(text=text, token_ids=[1], finish_reason=stop, logprobs={"top_logprobs": [top()]})
            reply = dict(choices=[item], usage=dict(prompt_tokens=2, completion_tokens=1))
            with patch.object(runner, "post", side_effect=[{"tokens": [7, 8]}, reply]) as post:
                result = runner.run_case(case, effort="low")
            self.assertEqual(post.call_args_list[0].args[1]["chat_template_kwargs"], {"reasoning_effort": "low"})
            self.assertFalse(post.call_args_list[1].args[1]["skip_special_tokens"])
            return result

        self.assertTrue(run("17 or 99</think>\n20<|im_end|>")["answer_ok"])
        self.assertFalse(run("20</think>21")["final_ok"])
        self.assertFalse(run("20", "length")["final_ok"])
        with self.assertRaises(ValueError):
            run("20")
        with self.assertRaises(ValueError):
            run("</think>12</think>20")

    def test_integer_explanation_and_repeated_answer(self):
        for text in ("站点的编号是 **123456**。", "123456\n123455 + 1 = 123456"):
            self.assertTrue(verdict(text, "123456", "stop")["final_ok"])
        self.assertEqual(extract_integer("−3", "stop"), ("-3", "formatted"))
        for text in ("17（20 − 3 = 17）", "17 (20-3=17)", "**2+15=17**\n输出：\n17"):
            self.assertEqual(extract_integer(text, "stop"), ("17", "equation"))
        for text in ("17（20-3=18）", "17(20-2=18)", "17(20-3=17）", "**2+15=17**\n输出：\n18"):
            self.assertIsNone(extract_integer(text, "stop")[0])
        for text in ("123457\n123455 + 1 = 123456", "编号不是123456", "12\n12", "12 或 12",
                     "错误的编号是123456", "最长为25秒），最短为5秒，25-5=20"):
            self.assertIsNone(extract_integer(text, "stop")[0])

    def test_mtp_tail(self):
        plan = cases("mtp-tail")
        self.assertEqual([case.tokens for case in plan], list(range(3032, 3023, -1)))
        self.assertTrue(all(case.tokens + case.output == 3072 for case in plan))
        self.assertEqual(len({case.name for case in plan}), 9)
        a = report("mtp-tail")
        self.assertEqual(len(evaluate(a, 0.001)), 9)
        for r in a["rows"]:
            r.update(ids=list(range(r["budget"])), top=[top(49)] * r["budget"], finish="length")
            r["output_sha256"] = digest(r["ids"])
        self.assertEqual(evaluate(a, 0.001), [])
        b = copy.deepcopy(a)
        b["rows"][-1]["ids"][-1] += 1
        b["rows"][-1]["output_sha256"] = digest(b["rows"][-1]["ids"])
        self.assertIn("first token divergence at 48", str(compare(a, b, 0.001)))

    def test_mtp_overlap(self):
        data = report("mtp-overlap")
        data["peak_running"] = 4
        self.assertEqual(len(data["rows"]), 10)
        for r in data["rows"][1:-1]:
            self.assertEqual((r["input"], r["budget"]), (3025, 47))
            r.update(ids=list(range(47)), top=[top(48) for _ in range(47)], finish="length")
            r["output_sha256"] = digest(r["ids"])
        self.assertFalse(evaluate(data, 0.001))
        data["peak_running"] = 2
        self.assertIn("expected 4 requests running together, observed 2", evaluate(data, 0.001))
        sample = data["rows"][5]
        sample["ids"][14] += 1
        sample["output_sha256"] = digest(sample["ids"])
        self.assertIn("overlap-0: serial vs concurrent first token divergence at 15", evaluate(data, 0.001))
        data["rows"][2]["top"][4]["token_id:4"] -= 0.125
        self.assertIn("overlap-1: serial repeat top logprob delta 0.125 at 5", evaluate(data, 0.001))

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

    def test_mixed_retrieval(self):
        plan = cases("mixed")
        self.assertEqual(plan[1:5], plan[5:9])
        for case, length, code in zip(plan[1:5], (4353, 4735, 5137, 6015),
                                      ("358924", "671239", "843120", "934251"), strict=True):
            prompt, answer = build(case, encode)
            self.assertEqual((len(prompt), answer), (length, code))
            self.assertIn(code, "".join(map(chr, prompt)))
        data = report("mixed")
        for item in data["rows"][1:-1]:
            item.update(value_ok=True, top=[top(10)])
        data["peak_running"] = 2
        self.assertFalse(evaluate(data, 0))
        candidate = data["rows"][7]["top"][0]
        candidate["token_id:0"] -= 0.25
        self.assertIn("single-5137: serial vs concurrent top logprob delta 0.25 at 1", evaluate(data, 0.001))
        self.assertFalse(evaluate(data, 0.25))
        candidate["token_id:0"] += 0.25
        candidate["token_id:10"] = candidate.pop("token_id:9")
        self.assertIn("single-5137: serial vs concurrent top candidates changed at 1", evaluate(data, 0.25))
        candidate["token_id:9"] = candidate.pop("token_id:10")
        data["peak_running"] = 1
        self.assertIn("expected overlapping retrieval requests, observed 1", evaluate(data, 0))
        data["rows"][8].update(answer_ok=False, format_ok=False, value_ok=True)
        self.assertIn("9/single-6015: correct number, unexpected format", evaluate(data, 0))
        data["rows"][8]["value_ok"] = False
        self.assertIn("single-6015: answer mismatch", evaluate(data, 0))
        data["rows"][8]["top"] = [top()]
        with self.assertRaisesRegex(ValueError, "Top10"):
            evaluate(data, 0)

    def test_explicit_digit_instruction_keeps_strict_scoring(self):
        old, new = cases("mixed"), cases("mixed-digits")
        self.assertEqual(new[1:5], new[5:9])
        for a, b in zip(old[1:5], new[1:5], strict=True):
            x, expected = build(a, encode)
            y, answer = build(b, encode)
            self.assertEqual((len(x), expected), (len(y), answer))
            self.assertNotEqual(x, y)
            self.assertEqual(x[:len(x) // 2 + 24], y[:len(x) // 2 + 24])
            self.assertIn("只输出六位", "".join(map(chr, y)))
        data = report("mixed-digits")
        for item in data["rows"][1:-1]:
            item.update(value_ok=True, top=[top(10)])
        data["peak_running"] = 2
        self.assertFalse(evaluate(data, 0))
        with self.assertRaisesRegex(ValueError, "Suite mismatch"):
            compare(report("mixed"), data, 0)
        data["rows"][8].update(answer_ok=False, value_ok=True, format_ok=False)
        self.assertIn("9/single-6015: correct number, unexpected format", evaluate(data, 0))
        data["rows"][7]["top"][0]["token_id:0"] -= 0.25
        self.assertIn("single-5137: serial vs concurrent top logprob delta 0.25 at 1", evaluate(data, 0))

    def test_mixed_keeps_strict_format(self):
        reply = dict(choices=[dict(text="答案：934251", token_ids=[1], finish_reason="stop",
                                   logprobs=dict(top_logprobs=[top(10)]))],
                     usage=dict(prompt_tokens=6015, completion_tokens=1))
        with patch.object(runner, "encode", encode), patch.object(runner, "post", return_value=reply) as post:
            result = runner.run_case(cases("mixed")[4])
        self.assertEqual(post.call_args.args[1]["logprobs"], 10)
        self.assertTrue(result["value_ok"])
        self.assertFalse(result["format_ok"])
        self.assertFalse(result["answer_ok"])

    def test_shutdown_classification(self):
        from .shutdown import check_shutdown
        drain = ["API server: shutdown triggered", "EngineCore: request processing complete",
                 "MPClient: engine manager stopped"]
        end = ["Application shutdown complete."]
        trace = ["ERROR [async_llm.py:957] " + line for line in (
            "AsyncLLM output_handler failed.", "Traceback (most recent call last):",
            'File "/v1/async_llm.py", line 894, in output_handler',
            "outputs = await engine_core.get_output_async()", "^^^^",
            'File "/v1/core_client.py", line 1310, in get_output_async',
            "raise self._format_exception(outputs) from None",
            "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.",
        )]
        self.assertFalse(check_shutdown(drain + end, 0))
        self.assertTrue(check_shutdown(drain + trace + end, 0))
        for lines in [trace + drain + end, drain + trace[:-1] + end, drain + trace,
                      drain + ["ERROR device"] + end, drain + end + trace, drain + end + drain + end,
                      end + drain, drain + end + end, drain[1:] + drain + end,
                      ["EngineCore encountered a fatal error."] + drain + end]:
            with self.assertRaises(ValueError):
                check_shutdown(lines, 0)
        with self.assertRaises(ValueError):
            check_shutdown(drain + trace + end, 137)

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
        data["rows"][6]["top"][0]["token_id:0"] -= 0.25
        self.assertIn("copy-1: serial vs concurrent top logprob delta 0.25 at 1", evaluate(data, 0.001))
        self.assertFalse(evaluate(data, 0.25))
        data["rows"][6]["top"][0]["token_id:8"] = data["rows"][6]["top"][0].pop("token_id:0")
        self.assertIn("copy-1: serial vs concurrent top candidates changed at 1", evaluate(data, 0.25))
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
