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
        return extract_features(text)
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return extract_features_from_image(file_path)
    raise RuntimeError("Supported file types are PDF, PNG, JPG, JPEG, and WebP")
