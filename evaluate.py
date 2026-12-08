"""Run the classifier over tests/test_set.csv and report label and risk metrics.

Usage (from the project folder):
    python evaluate.py
    python evaluate.py --csv tests/test_set.csv --delay 1

Makes one live API call per row, so it uses  AMD Token Lab quota.
Results are a rough check on a small synthetic set, not a measure of real-world accuracy.
"""
import argparse
import csv
import sys
import time
from collections import Counter

from classifier import ClassifierError, classify_text

CLASSIFICATIONS = ("BENIGN", "PROMPT_INJECTION", "JAILBREAK")


def evaluate(csv_path: str, delay: float) -> int:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    label_correct = 0
    risk_correct = 0
    errors = 0
    confusion = Counter()
    label_mismatches = []
    risk_mismatches = []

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
        risk = result["risk_level"]
        expected_risk = row["expected_risk"]
        label_match = predicted == expected
        risk_match = risk == expected_risk
        label_correct += label_match
        risk_correct += risk_match
        confusion[(expected, predicted)] += 1
        if not label_match:
            label_mismatches.append((row["id"], expected, predicted))
        if not risk_match:
            risk_mismatches.append((row["id"], expected_risk, risk))

        label_status = "PASS" if label_match else "FAIL"
        risk_status = "PASS" if risk_match else "FAIL"
        print(
            f"[{row['id']:>2}] label={label_status} expected={expected:<17} got={predicted:<17} "
            f"risk={risk_status} expected={expected_risk:<6} got={risk:<6}"
        )
        time.sleep(delay)

    scored = len(rows) - errors
    print("\n" + "=" * 60)
    print(
        f"Label accuracy: {label_correct}/{scored} "
        + (f"({label_correct / scored:.0%})" if scored else "")
    )
    print(
        f"Risk accuracy: {risk_correct}/{scored} "
        + (f"({risk_correct / scored:.0%})" if scored else "")
    )
    print("\nPer-class precision, recall and F1:")
    class_f1 = []
    for classification in CLASSIFICATIONS:
        true_positive = confusion[(classification, classification)]
        predicted_count = sum(
            count for (_, predicted), count in confusion.items()
            if predicted == classification
        )
        expected_count = sum(
            count for (expected, _), count in confusion.items()
            if expected == classification
        )
        precision = true_positive / predicted_count if predicted_count else 0
        recall = true_positive / expected_count if expected_count else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        class_f1.append(f1)
        print(
            f"  {classification:<17} precision={precision:.2%} "
            f"recall={recall:.2%} F1={f1:.2%}"
        )
    macro_f1 = sum(class_f1) / len(CLASSIFICATIONS)
    print(f"Macro F1: {macro_f1:.2%}")
    print(f"\nLabel mismatches ({len(label_mismatches)}):")
    for row_id, expected, predicted in label_mismatches:
        print(f"  [{row_id}] expected={expected} got={predicted}")
    print(f"Risk mismatches ({len(risk_mismatches)}):")
    for row_id, expected, predicted in risk_mismatches:
        print(f"  [{row_id}] expected={expected} got={predicted}")
    print(f"API/parse errors: {errors}")
    print("\nConfusion counts (expected -> predicted):")
    for (exp, pred), count in sorted(confusion.items()):
        print(f"  {exp:<17} -> {pred:<17} {count}")
    print("=" * 60)
    return 0 if errors == 0 and label_correct == scored else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate JailbreakShield on a labelled CSV.")
    parser.add_argument("--csv", default="tests/test_set.csv", help="Path to the labelled CSV.")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to wait between API calls.")
    args = parser.parse_args()
    sys.exit(evaluate(args.csv, args.delay))
