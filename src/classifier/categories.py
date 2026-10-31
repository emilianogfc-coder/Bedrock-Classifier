import re
from pathlib import Path
 
import yaml
 
from classifier import config
 
 
def parse_filename(filename: str) -> tuple[str, str]:
    """acme_lugar_para_trabajar_20261028.csv -> ("acme_lugar_para_trabajar", "20261028")"""
    match = re.match(config.FILENAME_PATTERN, Path(filename).name)
    if not match:
        raise ValueError(f"Expected <survey_type>_<YYYYMMDD>.csv, got: {filename}")
    return match["survey_type"], match["date"]

def load_categories(survey_type: str) -> dict:
    """"Load categories/<survey_type>.yaml and add the list of valid codes."""
    path = config.CATEGORIES_DIR / f"{survey_type}.yaml"
    with path.open(encoding="utf-8") as file:
        survey = yaml.safe_load(file)
    survey["codes"] = [category["code"] for category in survey["categories"]]
    return survey