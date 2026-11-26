import logging
import tempfile
from pathlib import Path

from agents.rag_agent.doc_parser import MedicalDocParser
from .extractor import extract_features, extract_features_from_image


LOGGER = logging.getLogger(__name__)


def text_from_pdf(pdf_path: str) -> str:
    with tempfile.TemporaryDirectory() as output_dir:
        parsed_document, _images = MedicalDocParser().parse_document(
            pdf_path,
            output_dir,
            do_ocr=True,
            do_tables=True,
        )
        exporter = getattr(parsed_document, "export_to_markdown", None)
        if callable(exporter):
            text = exporter()
        else:
            text = str(parsed_document)
        if not text or len(text.strip()) < 20:
            raise RuntimeError("The PDF text could not be extracted clearly")
        return text


def extract_from_upload(file_path: str):
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        text = text_from_pdf(file_path)
        features = extract_features(text)
    elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        features = extract_features_from_image(file_path)
    else:
        raise RuntimeError("Supported file types are PDF, PNG, JPG, JPEG, and WebP")

    if not features.model_dump(exclude_none=True):
        raise RuntimeError(
            "No health values could be read from this file. Upload a clearer, well-lit "
            "image of the report or type the values with their units."
        )
    return features
