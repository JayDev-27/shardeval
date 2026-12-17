"""Tests for model flags with check mode in rule mode."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from shardeval.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


class CheckModelFlagTests(unittest.TestCase):
    def test_check_rule_mode_rejects_model_flags(self):
        for flags in (
            ["--model", "gpt-xyz"],
            ["--base-url", "http://localhost:9/v1"],
            ["--timeout", "5"],
            ["--temperature", "0.5"],
        ):
            with self.subTest(flags=flags):
                err = io.StringIO()
                with redirect_stderr(err):
                    with self.assertRaises(SystemExit) as raised:
                        main(["--check", str(FIXTURES / "tasks.csv"), *flags])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--check in rule mode", err.getvalue())
                self.assertIn(flags[0], err.getvalue())
                self.assertIn("--llm-shard", err.getvalue())

    def test_plain_check_still_passes(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--check", str(FIXTURES / "tasks.csv")])
        self.assertEqual(code, 0)
        self.assertIn("total: 2 tasks", out.getvalue())


if __name__ == "__main__":
    unittest.main()
