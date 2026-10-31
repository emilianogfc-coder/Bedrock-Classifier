import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from classifier import config


def evaluate(filename: str) -> None:
    stem = Path(filename).stem
    results = pd.read_csv(config.s3_uri(config.RESULTS_DIR, f"{stem}_classified.csv"),
                          dtype=str, keep_default_na=False, encoding="utf-8-sig")
    truth = pd.read_csv(config.s3_uri(config.EVAL_DIR, f"{stem}_ground_truth.csv"), dtype=str)
    df = results.merge(truth, on=config.ID_COLUMN).rename(
        columns={"expected_classification": "expected", "classification": "predicted"})

    expected, predicted = df["expected"], df["predicted"]
    labels = sorted(expected.unique())
    errors = df[expected != predicted]

    print(f"Accuracy: {accuracy_score(expected, predicted):.1%}   "
          f"Macro F1: {f1_score(expected, predicted, labels=labels, average='macro'):.1%}   "
          f"Errors: {len(errors)} of {len(df)}\n")
    print(classification_report(expected, predicted, labels=labels, zero_division=0))
    print("Most frequent confusions (expected -> predicted):")
    print(errors.value_counts(["expected", "predicted"]).head(10).to_string())

    errors_uri = config.s3_uri(config.EVAL_DIR, f"{stem}_errors.csv")
    errors[[config.ID_COLUMN, config.COMMENT_COLUMN, "expected", "predicted"]].to_csv(
        errors_uri, index=False, encoding="utf-8-sig")
    print(f"\nErrors saved to {errors_uri}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a survey's results with its ground truth.")
    parser.add_argument("filename", help="Original survey file name, e.g. acme_lugar_para_trabajar_20261028.csv")
    evaluate(parser.parse_args().filename)


if __name__ == "__main__":
    main()