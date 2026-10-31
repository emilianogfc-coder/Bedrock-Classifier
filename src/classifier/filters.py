import re

import pandas as pd
from unidecode import unidecode

from classifier import config

NO_CONTENT_ANSWERS = {
    "na", "n a", "no", "nada", "ninguno", "ninguna", "ningun", "sin comentarios", "sin comentario",
    "no aplica", "no tengo comentarios", "ok", "x",
}

def normalize(text: str) -> str:
    text = unidecode(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()

def keep_segments(df: pd.DataFrame) -> pd.DataFrame:
    return df[df[config.SEGMENT_COLUMN].isin(config.SEGMENTS_TO_CLASSIFY)].copy()

def is_no_content(normalized: str) -> bool:
    return normalized == "" or normalized in NO_CONTENT_ANSWERS