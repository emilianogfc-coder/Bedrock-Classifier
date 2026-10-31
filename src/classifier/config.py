import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES_DIR = PROJECT_ROOT / "categories"

# S3 storage

S3_BUCKET = os.getenv("S3_BUCKET")
S3_PREFIX = os.getenv("S3_PREFIX", "")
RAW_DIR = "raw"
PROCESSED_DIR = "processed"
RESULTS_DIR = "results"
LOGS_DIR = "logs"
EVAL_DIR = "eval"

# Model parameters
AWS_REGION = os.getenv("AWS_REGION", "us-east-2")
MODEL_ID = os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
TEMPERATURE = 0
MAX_TOKENS = 2000

# Classification
BATCH_SIZE = 25
MAX_CONCURRENCY = 5
MAX_RETRIES = 3

# Data schema
ID_COLUMN = "survey_id"
COMMENT_COLUMN = "comment"
SEGMENT_COLUMN = "segment"
SEGMENTS_TO_CLASSIFY = ("Detractor", "Passive")
OUTPUT_COLUMNS = ("survey_id", "comment", "classification")
FILENAME_PATTERN = r"^(?P<survey_type>[a-z0-9_]+)_(?P<date>\d{8})\.csv$"

# Labels assigned by code
NO_CONTENT_LABEL = "SIN_CONTENIDO"
NO_IMPROVEMENT_LABEL = "SIN_AREA_DE_MEJORA"
ERROR_LABEL = "NOT SURE"

def s3_uri(folder: str, filename: str = "") -> str:
    """Build an S3 URI, e.g. s3_uri(RAW_DIR, "file.csv") -> s3://bucket/prefix/raw/file.csv"""
    parts = [p.strip("/") for p in (S3_PREFIX, folder, filename) if p]
    return f"s3://{S3_BUCKET}/" + "/".join(parts)

def get_chat_model():
    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model=MODEL_ID,
        region_name=AWS_REGION,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
    )