import json
from pathlib import Path

import fsspec
import pandas as pd

from classifier import config

def read_survey(filename: str) -> pd.DataFrame:
    columns = [config.ID_COLUMN, config.SEGMENT_COLUMN, config.COMMENT_COLUMN]
    
    return pd.read_csv(config.s3_uri(config.RAW_DIR, filename), usecols=columns, dtype=str, keep_default_na=False)

def write_processed(df: pd.DataFrame, filename: str) -> str:
    uri = config.s3_uri(config.PROCESSED_DIR, Path(filename).stem + ".parquet")
    df.to_parquet(uri, index=False)
    return uri

def write_results(df: pd.DataFrame, filename: str) -> str:
    uri = config.s3_uri(config.RESULTS_DIR, Path(filename).stem + "_classified.csv")
    df.to_csv(uri, index = False, encoding = "utf-8")
    return uri

def write_run_log(run_info: dict, filename: str) -> str:
    uri = config.s3_uri(config.LOGS_DIR, Path(filename).stem + "_run.json")
    with fsspec.open(uri, "w", encoding="utf-8") as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)
    return uri