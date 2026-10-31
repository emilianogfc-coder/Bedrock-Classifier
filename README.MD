# Comment Classifier with Bedrock

Classifies comments from surveys into specific categories using an LLM on Amazon Bedrock.

Each type has its own set of categories, defined in a YAML file. The Pipeline
picks the right one from the input file name, so adding a new survey type requires
no code changes.

## How it works

`raw/<survey>_<YYYYMMDD>.csv` (S3)
- Keep the Detractor and Passive responses
- Label empty answers ("n/a", "ninguno", "-") as `SIN_CONTENIDO` without calling the model
- Duplicate identical comments
- Classify in batches, asynchronously with Claude on Bedrock
- Copy each label back to every duplicate

Returns: `survey_id`, `comment`, `classification`

Only `survey_id`, `segment` and `comment` are sent to the model. Names, emails and other columns related to sensible information 
never leave the input file.

## Project Structure

categories/
src/classifier/
    config.py
    categories.py
    prompts.py
    bedrock.py
    filters.py
    io.py
    pipeline.py
    evaluate.py

## Setup

Requirements: Python 3.10 + an AWS environment
- Read and wirthe the project's S3 folder (`s3:ListBucket`, `s3:GetObject`, `s3:PutObject`)
- Call Bedrock (`bedrock:InvokeModel`) for the configured model, with model access enabled in
the Bedrock console.

``` bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

Upload a survey to `raw/` in your S3 folder. The file must follow `<survey_type>_<YYYYMMDD>.csv`, and `categories/<survey_type>.yaml` must exist.

```
classify-survey <survey_type>_<YYYYMMDD>.csv
```

## Configuration
Defaults live in `src/classifier/config.py`. These can be overriden in `.env`:

|**Variable**|**Default**|**Description**|
|------------|-----------|---------------|
|`S3_BUCKET`|(required)|Bucket for inputs and outputs|
|`S3_PREFIX`|empty|Folder inside the bucket|
|`AWS_REGION`|`us-east-2`|Bedrock region|
|`MODEL_ID`|`us.anthropic.claude-haiku-4-5-20251001-v1:0`|Bedrock model of inference profile|

All data used during development is synthetic.