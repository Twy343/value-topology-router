"""Run the recorded-candidate demo through its public command line."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ReplayDemoTests(unittest.TestCase):
    @staticmethod
    def run_example(item):
        return subprocess.run(
            [sys.executable, "report_replay/recover.py", "--example", str(item)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_opening_example(self):
        result = self.run_example(1183)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [" ".join(line.split()) for line in result.stdout.splitlines()]
        self.assertIn("gsm8k/test/1183 | Recorded candidate replay", lines)
        self.assertIn("Fixed two [13, 5] -> 13 (2 draws, 599 tokens)", lines)
        self.assertIn("Two-first [13, 5, 11, 11, 7, 7] -> 11 (6 draws, 1854 tokens)", lines)
        self.assertIn("ESC-2 [13, 5, 11, 11] -> 11 (4 draws, 1241 tokens)", lines)
        self.assertEqual(lines[-1], "Reference: 11")

    def test_unknown_example_suggests_recovery(self):
        result = self.run_example(99999)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("gsm8k/test/99999", result.stderr)
        self.assertIn("1183", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
