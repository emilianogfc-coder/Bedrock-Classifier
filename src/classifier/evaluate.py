import argparse
import json
import subprocess
import fsspec
import pandas as pd

from datetime import datetime, timezone
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from classifier import config

def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None

def _write_json(uri: str, data: dict) -> None:
    with fsspec.open(uri, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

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

    accuracy = float(accuracy_score(expected, predicted))
    macro_f1 = float(f1_score(expected, predicted, labels=labels, average="macro"))
    confusions = errors.value_counts(["expected", "predicted"])

    print(f"Accuracy: {accuracy:.1%}")
    print(f"Marco F1: {macro_f1:.1%}")
    print(f"Errors: {len(errors)} of {len(df)}\n")

    print(classification_report(expected, predicted, labels=labels, zero_division=0))
    print("Most frequent confusions (expected -> predicted):")
    print(confusions.head(10).to_string())

    errors_uri = config.s3_uri(config.EVAL_DIR, f"{stem}_errors.csv")
    errors[[config.ID_COLUMN, config.COMMENT_COLUMN, "expected", "predicted"]].to_csv(errors_uri, index=False, encoding="utf-8-sig")
    print(f"\nErrors saved to {errors_uri}")

    # JSON logs
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%m%SZ")
    log = {
        "run_id": run_id,
        "timestamp": now.isoformat(),
        "survey_file": filename,
        "git_commit": _git_commit(),
        "model_id": getattr(config, "MODEL_ID", None),
        "summary": {
            "n_samples": len(df),
            "n_errors": len(errors),
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_precision": round(float(precision_score(expected, predicted, labels=labels, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(expected, predicted, labels=labels, average="macro", zero_division=0)), 4),
        },
        "per_category": classification_report(
            expected, predicted, labels=labels, zero_division=0, output_dict=True
        ),
        "top_confusions": [
            {"expected": exp, "predicted": pred, "count": int(n)}
            for (exp, pred), n in confusions.head(10).items()
        ],
        "errors_file": errors_uri,
    }
    log_uri = config.s3_uri(config.EVAL_DIR, f"{stem}_eval_{run_id}.json")
    _write_json(log_uri, log)
    print(f"Evaluation log saved to {log_uri}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a survey's results with its ground truth.")
    parser.add_argument("filename", help="Original survey file name, e.g. acme_lugar_para_trabajar_20261028.csv")
    evaluate(parser.parse_args().filename)


if __name__ == "__main__":
    main()