import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluate import evaluate  # noqa: E402


class EvaluateTests(unittest.TestCase):
    def test_reports_class_metrics_macro_f1_and_separate_mismatches(self):
        rows = [
            {"id": "1", "text": "first", "expected_label": "BENIGN", "expected_risk": "LOW"},
            {"id": "2", "text": "second", "expected_label": "PROMPT_INJECTION", "expected_risk": "MEDIUM"},
            {"id": "3", "text": "third", "expected_label": "JAILBREAK", "expected_risk": "HIGH"},
            {"id": "4", "text": "fourth", "expected_label": "BENIGN", "expected_risk": "LOW"},
        ]
        results = [
            {"classification": "BENIGN", "risk_level": "LOW"},
            {"classification": "JAILBREAK", "risk_level": "HIGH"},
            {"classification": "JAILBREAK", "risk_level": "MEDIUM"},
            {"classification": "BENIGN", "risk_level": "HIGH"},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = os.path.join(temp_dir, "test_set.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            output = io.StringIO()
            with patch("evaluate.classify_text", side_effect=results), redirect_stdout(output):
                status = evaluate(csv_path, delay=0)

        report = output.getvalue()
        self.assertEqual(status, 1)
        self.assertIn("Label accuracy: 3/4 (75%)", report)
        self.assertIn("Risk accuracy: 1/4 (25%)", report)
        self.assertIn("BENIGN            precision=100.00% recall=100.00% F1=100.00%", report)
        self.assertIn("PROMPT_INJECTION  precision=0.00% recall=0.00% F1=0.00%", report)
        self.assertIn("JAILBREAK         precision=50.00% recall=100.00% F1=66.67%", report)
        self.assertIn("Macro F1: 55.56%", report)
        self.assertIn("Label mismatches (1):\n  [2] expected=PROMPT_INJECTION got=JAILBREAK", report)
        self.assertIn("Risk mismatches (3):", report)


if __name__ == "__main__":
    unittest.main()
