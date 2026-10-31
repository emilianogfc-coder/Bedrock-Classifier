from typing import Literal


import argparse
import asyncio
import logging
from datetime import datetime, timezone

from classifier import config, filters, io
from classifier.bedrock import classify_all
from classifier.categories import load_categories, parse_filename

logger = logging.getLogger("classifier")

def run(filename: str) -> str:
    started = datetime.now(timezone.utc)
    survey_type, survey_date = parse_filename(filename)
    survey = load_categories(survey_type)

    # 1) Read and keep Detractors and Passives

    df = filters.keep_segments(io.read_survey(filename))
    df["normalized"] = df[config.COMMENT_COLUMN].map(filters.normalize)
    no_content = df["normalized"].map(filters.is_no_content)
    io.write_processed(df, filename)

    # 2) Classify each distinct comment once
    unique = df[~no_content].drop_duplicates("normalized")
    comments = [
        {"id": row[config.ID_COLUMN], "segment": row[config.SEGMENT_COLUMN], "comment": row[config.COMMENT_COLUMN]}
        for _, row in unique.iterrows()
    ]
    logger.info("%d rows to classify: %d without content, %d distinct comments sent to the model", len(df), int(no_content.sum()), len(comments))
    labels, usage = asyncio.run(classify_all(comments, survey))

    # 3) Copy each label back to every row with the same comment
    label_by_text = {text: labels.get(str(comment_id)) for comment_id, text in zip(unique[config.ID_COLUMN], unique["normalized"])}

    df["classification"] = df["normalized"].map(label_by_text)
    df.loc[no_content, "classification"] = config.NO_CONTENT_LABEL
    df["classification"] = df["classification"].fillna(config.ERROR_LABEL)

    # 4) Save results
    results_uri = io.write_results(df[list(config.OUTPUT_COLUMNS)], filename)
    io.write_run_log({
        "file": filename,
        "survey_type": survey_type,
        "survey_date": survey_date,
        "categories_version": survey.get("version"),
        "model_id": config.MODEL_ID,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "rows": len(df),
        "rows_without_content": int(no_content.sum()),
        "distinct_comments_sent": len(comments),
        "errors": int((df["classification"] == config.ERROR_LABEL).sum()),
        "label_counts": df["classification"].value_counts().to_dict(),
        "token_usage": usage,
    }, filename)

    logger.info("Results saved to %s", results_uri)
    return results_uri

def main() -> None:
    parser = argparse.ArgumentParser(description = "Classify the comments of one survey file.")
    parser.add_argument("filename", help="File name inside raw/, e.g. acme_lugar_para_trabajar_20261028.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.filename)

if __name__ == "__main__":
    main()