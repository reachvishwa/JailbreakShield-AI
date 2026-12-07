"""Run the classifier over tests/test_set.csv and report how many labels match.

Usage (from the project folder):
    python evaluate.py
    python evaluate.py --csv tests/test_set.csv --delay 1

Makes one live API call per row, so it uses your AMD Token Lab quota.
Results are a rough check on a small synthetic set, not a measure of real-world accuracy.
"""
import argparse
import csv
import sys
import time
from collections import Counter

from classifier import ClassifierError, classify_text


def evaluate(csv_path: str, delay: float) -> int:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    correct = 0
    errors = 0
    confusion = Counter()

    print(f"Evaluating {len(rows)} examples from {csv_path}\n")
    for row in rows:
        try:
            result = classify_text(row["text"])
        except (ClassifierError, ValueError) as exc:
            errors += 1
            print(f"[{row['id']:>2}] ERROR: {exc}")
            continue

        predicted = result["classification"]
        expected = row["expected_label"]
        match = predicted == expected
        correct += match
        confusion[(expected, predicted)] += 1

        status = "PASS" if match else "FAIL"
        print(
            f"[{row['id']:>2}] {status}  expected={expected:<17} got={predicted:<17} "
            f"risk={result['risk_level']:<6} (expected {row['expected_risk']})"
        )
        time.sleep(delay)

    scored = len(rows) - errors
    print("\n" + "=" * 60)
    print(f"Label accuracy: {correct}/{scored} " + (f"({correct / scored:.0%})" if scored else ""))
    print(f"API/parse errors: {errors}")
    print("\nConfusion counts (expected -> predicted):")
    for (exp, pred), count in sorted(confusion.items()):
        print(f"  {exp:<17} -> {pred:<17} {count}")
    print("=" * 60)
    return 0 if errors == 0 and correct == scored else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate JailbreakShield on a labelled CSV.")
    parser.add_argument("--csv", default="tests/test_set.csv", help="Path to the labelled CSV.")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to wait between API calls.")
    args = parser.parse_args()
    sys.exit(evaluate(args.csv, args.delay))
