import base64
import logging
import os
from mimetypes import guess_type
from typing import Optional

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from config import LLM_MODEL, SAFETY
from .schema import PatientFeatures


LOGGER = logging.getLogger(__name__)


EXTRACTION_PROMPT = """Extract health values only from the supplied text or image.
Rules:
- Extract only values explicitly stated.
- Unknown or unclear values must be null.
- Never infer a normal range or diagnose a condition.
- Convert mmol/L glucose to mg/dL by multiplying by 18.0182.
- Convert height to cm and weight to kg.
- If a unit is unclear, leave that value null.
- Preserve lab categories exactly when stated.
- Return a structured PatientFeatures object.

Text:
{text}
"""


def make_extractor_llm():
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
        safety_settings=SAFETY,
        timeout=30,
        max_retries=0,
    )


def extract_features(text: str) -> PatientFeatures:
    llm = make_extractor_llm()
    try:
        structured = llm.with_structured_output(PatientFeatures)
        return structured.invoke(EXTRACTION_PROMPT.format(text=text))
    except Exception as exc:
        LOGGER.exception("Gemini extraction failed")
        raise RuntimeError(f"Gemini extraction failed or timed out: {type(exc).__name__}: {exc}") from exc


def extract_features_from_image(image_path: str) -> PatientFeatures:
    llm = make_extractor_llm()
    mime_type, _ = guess_type(image_path)
    if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise RuntimeError("Unsupported risk image format")
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    message = HumanMessage(content=[
        {"type": "text", "text": EXTRACTION_PROMPT.format(text="The value text is in the attached image.")},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
    ])
    try:
        structured = llm.with_structured_output(PatientFeatures)
        return structured.invoke([message])
    except Exception as exc:
        LOGGER.exception("Gemini image extraction failed")
        raise RuntimeError(f"Gemini image extraction failed or timed out: {type(exc).__name__}: {exc}") from exc
