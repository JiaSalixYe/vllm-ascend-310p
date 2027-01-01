# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from scripts.internal import check_qsa_switch as switch


class SwitchChecks(unittest.TestCase):
    def test_align(self):
        def count(prompt):
            return 30 * prompt.count("这是一段") + prompt.count("江") + 56

        for n in (16384, 65536, 131072):
            prompt = switch.align(n, count)
            self.assertEqual(count(prompt), n - 3)
            self.assertEqual(prompt.count("731924"), 1)
            self.assertTrue(prompt.endswith("只回答六位数字。"))
        with self.assertRaises(ValueError):
            switch.align(16384, lambda _: 25000)

    def test_crossing_and_answer_are_both_required(self):
        for n, m, answer, ok in ((16381, 7, "731924", True), (16381, 5, "731924", False),
                                 (16380, 8, "731924", False), (16381, 7, "123456", False)):
            with patch.object(switch, "align", return_value="测试"), redirect_stdout(StringIO()), \
                    patch.object(switch.http.client, "HTTPConnection") as factory:
                response = factory.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(dict(
                    choices=[dict(message=dict(content=answer), finish_reason="stop")],
                    usage=dict(prompt_tokens=n, completion_tokens=m)))
                self.assertEqual(switch.measure(16384), ok)
                factory.return_value.close.assert_called_once()
