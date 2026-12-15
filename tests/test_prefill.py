# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from scripts.numeric_answer import after_blank, numeric_options, numeric_prompt
from .compare_prefill import align, trace_delta


def raw(token):
    return "P47_RAW " + json.dumps(["case", "ab" * 32, [token, 2, 3, 4, 5], [5, 4, 3, 2, 1], 248320])


class TraceTests(unittest.TestCase):
    def test_rejected_draft_and_preceding_chunk(self):
        rows = {"case": {"input": 4097, "ids": [6, 7, 8]}}
        trace = [
            raw(99), "P47_POS case 4097 4096 4096 1",
            raw(6), "P47_POS case 4097 4097 1 1",
            raw(7), raw(99), "P47_POS case 4097 4099 2 2",
            raw(8), raw(99), "P47_POS case 4097 4100 2 2",
        ]
        self.assertEqual([row[1][0] for row in align(trace, rows)["case"]], [6, 7, 8])
        with self.assertRaisesRegex(ValueError, "greedy mismatch"):
            align(trace[:-3], rows)
        with self.assertRaisesRegex(ValueError, "Missing final position"):
            align(trace[:-1], rows)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            align(trace[:4], rows)

    def test_raw_logits_require_equal_length_and_content(self):
        self.assertEqual(trace_delta([1, 2, 3], [1, 2, 3]), ([], 0))
        self.assertEqual(trace_delta([1, 2, 3], [1, 4, 5]), ([2, 3], 0))
        self.assertEqual(trace_delta([1, 2, 3], [1]), ([], -2))
        self.assertEqual(trace_delta([1], [1, 2, 3]), ([], 2))

    def test_separator_retry(self):
        options = numeric_options(lambda text, chat: [len(text)])
        self.assertIn("前导零", numeric_prompt("编号？"))
        empty = dict(finish_reason="stop", text="", token_ids=[1], stop_reason=1)
        question, remaining = after_blank("编号？", 256, empty, options)
        self.assertIn("编号？", question)
        self.assertEqual(remaining, 255)
        for changes in (dict(text="047395"), dict(text=" "), dict(stop_reason=2),
                        dict(token_ids=[99], stop_reason=99), dict(finish_reason="length")):
            self.assertIsNone(after_blank("编号？", 256, {**empty, **changes}, options))
        self.assertIsNone(after_blank("编号？", 1, empty, options))
