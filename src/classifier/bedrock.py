import asyncio
import logging
from typing import Literal

from pydantic import BaseModel

from classifier import config
from classifier.prompts import build_system_prompt, build_user_message

logger = logging.getLogger(__name__)

def build_structured_model(codes: list[str]):
    """Chat model that must answer with a BatchResult. Literal limits answers to the survey's codes."""

    class Classification(BaseModel):
        id: int | str
        classification: Literal[tuple(codes)]

    class BatchResult(BaseModel):
        """Record the category assigned to each comment."""
        classification: list[Classification]

    return config.get_chat_model().with_structured_output(BatchResult, include_raw = True)

async def classify_batch(model, system_prompt: str, batch: list[dict], semaphore: asyncio.Semaphore, usage: dict) -> dict[str, str]:
    """Classify one batch. Comments with a missing or invalid answer are retried on their own."""
    labels: dict[str, str] = {}
    pending = batch

    for attempt in range(config.MAX_RETRIES + 1):
        async with semaphore:
            response = await model.ainvoke([("system", system_prompt), ("human", build_user_message(pending))])
            
        tokens = response["raw"].usage_metadata or {}
        usage["input_tokens"] += tokens.get("input_tokens", 0)
        usage["output_tokens"] += tokens.get("output_tokens", 0)

        if response["parsed"] is not None:
            pending_ids = {str(item["id"]) for item in pending}
            for result in response["parsed"].classification:
                if str(result.id) in pending_ids:
                    labels[str(result.id)] = result.classification

        pending = [item for item in pending if str(item["id"]) not in labels]
        if not pending:
            break
        logger.warning("Attempt %d: %d comments without a valid label, retrying", attempt + 1, len(pending))

    if pending:
        logger.error("Gave up on %d comments: %s", len(pending), [item["id"] for item in pending])
    
    return labels

async def classify_all(comments: list[dict], survey: dict) -> dict[str, str]:
    """Classify comments [{"id", "segment", "comment"}, ...] -> {id: category_code}.
    
    Ids that could not be classified after all retries are missing from the result.
    """

    model = build_structured_model(survey["codes"])
    system_prompt = build_system_prompt(survey)
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENCY)
    usage = {"input_tokens": 0, "output_tokens": 0}

    batches = [comments[i:i + config.BATCH_SIZE] for i in range(0, len(comments), config.BATCH_SIZE)]
    logger.info("Classifying %d comments in %d batches with %s", len(comments), len(batches), config.MODEL_ID)

    results = await asyncio.gather(*[
        classify_batch(model, system_prompt, batch, semaphore, usage) for batch in batches
    ])

    labels = {comment_id: code for result in results for comment_id, code in result.items()}
    logger.info("Classified %d/%d comments. Tokens used: %s", len(labels), len(comments), usage)
    return labels, usage