"""Multimodal Input Processing Layer: PDFs (+OCR), TXT/MD, CSV (+EDA), Images (+Gemini Vision/OCR), and cached web grounding."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.code_interpreter import CodeInterpreter
from src.config import config, get_logger
from src.llm_factory import BaseLLMClient, analyze_image_with_vlm

logger = get_logger(__name__)

try:
    from duckduckgo_search import DDGS

    DDGS_AVAILABLE = True
except ImportError:
    DDGS = None  # type: ignore[assignment]
    DDGS_AVAILABLE = False

try:
    import pytesseract
    from pdf2image import convert_from_path
    from PIL import Image

    OCR_AVAILABLE = True
except ImportError:
    pytesseract = None  # type: ignore[assignment]
    convert_from_path = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    OCR_AVAILABLE = False


@dataclass
class UploadedPayload:
    """Framework-agnostic uploaded file payload (works for Streamlit, FastAPI, and CLI)."""

    name: str
    content: bytes


def _normalize_file(file_obj: Any) -> UploadedPayload:
    if isinstance(file_obj, UploadedPayload):
        return file_obj
    if isinstance(file_obj, (str, Path)):
        p = Path(file_obj)
        return UploadedPayload(name=p.name, content=p.read_bytes())
    if isinstance(file_obj, tuple) and len(file_obj) == 2:
        return UploadedPayload(name=str(file_obj[0]), content=bytes(file_obj[1]))
    if hasattr(file_obj, "name") and hasattr(file_obj, "getvalue"):
        return UploadedPayload(name=str(file_obj.name), content=bytes(file_obj.getvalue()))
    if hasattr(file_obj, "filename") and hasattr(file_obj, "file"):
        return UploadedPayload(name=str(file_obj.filename), content=file_obj.file.read())
    raise TypeError(f"Unsupported uploaded file type: {type(file_obj).__name__}")


def _init_cache(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS web_cache
               (query TEXT PRIMARY KEY, result TEXT, timestamp REAL)"""
        )
        conn.commit()


def _get_cached_search(query: str, max_age_seconds: int | None = None) -> list[dict[str, Any]] | None:
    ttl = max_age_seconds or config.web_cache_ttl_seconds
    db_path = config.cache_db_path
    try:
        _init_cache(db_path)
        with sqlite3.connect(str(db_path)) as conn:
            row = conn.execute(
                "SELECT result, timestamp FROM web_cache WHERE query=?", (query,)
            ).fetchone()
        if row and (time.time() - float(row[1]) < ttl):
            return json.loads(row[0])
    except Exception as exc:  # noqa: BLE001
        logger.debug("Web cache lookup failed: %s", exc)
    return None


def _save_to_cache(query: str, results: list[dict[str, Any]]) -> None:
    db_path = config.cache_db_path
    try:
        _init_cache(db_path)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "REPLACE INTO web_cache (query, result, timestamp) VALUES (?, ?, ?)",
                (query, json.dumps(results), time.time()),
            )
            conn.commit()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Web cache write failed: %s", exc)


def _extract_pdf_text(tmp_path: str, filename: str) -> list[Document]:
    """Extract PDF pages with pypdf / PyPDFLoader, falling back to OCR for scanned PDFs."""
    docs: list[Document] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(tmp_path)
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "title": f"{filename} (p. {idx + 1})", "page": idx + 1, "type": "pdf"},
                    )
                )
    except Exception as exc:  # noqa: BLE001
        logger.debug("pypdf extraction error for %s: %s", filename, exc)

    if docs:
        return docs

    # OCR fallback for image-only / scanned PDFs
    if OCR_AVAILABLE and convert_from_path is not None and pytesseract is not None:
        logger.info("Running Tesseract OCR on scanned PDF: %s", filename)
        try:
            images = convert_from_path(tmp_path)
            ocr_pages = [pytesseract.image_to_string(img) for img in images]
            combined = "\n".join(p.strip() for p in ocr_pages if p.strip())
            if combined:
                return [
                    Document(
                        page_content=combined,
                        metadata={"source": filename, "title": f"{filename} (OCR)", "type": "ocr_pdf"},
                    )
                ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR failed for scanned PDF %s: %s", filename, exc)

    return []


class MultimodalProcessor:
    """Ingests PDFs, text/markdown files, CSV datasets, images, and optional web search results."""

    @staticmethod
    def fetch_live_web_context(topic: str, *, enabled: bool | None = None) -> list[Document]:
        """Fetch live academic web context only when explicitly enabled."""
        is_enabled = config.enable_web_search if enabled is None else enabled
        if not is_enabled or not DDGS_AVAILABLE or not topic.strip():
            return []

        query = f"{topic} research paper survey methodology"
        cached = _get_cached_search(query)
        results: list[dict[str, Any]] = []

        if cached is not None:
            logger.info("Using cached web results for topic '%s'.", topic)
            results = cached
        else:
            try:
                with DDGS(timeout=8) as ddgs:
                    results = list(ddgs.text(query, max_results=4))
                if results:
                    _save_to_cache(query, results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live web grounding failed for '%s': %s", topic, exc)
                return []

        docs: list[Document] = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", f"Web Source {idx}")
            body = item.get("body", "").strip()
            href = item.get("href", f"web://result-{idx}")
            if not body:
                continue
            docs.append(
                Document(
                    page_content=f"Title: {title}\nSummary: {body}",
                    metadata={"source": href, "title": title, "type": "web"},
                )
            )
        return docs

    @staticmethod
    def process_files(
        uploaded_files: list[Any],
        topic: str = "",
        *,
        llm: BaseLLMClient | None = None,
        artifact_dir: Path | None = None,
    ) -> tuple[list[Document], str, list[str]]:
        """Process multimodal uploads into LangChain Documents, summary text, and generated plot paths."""
        documents: list[Document] = []
        structured_blocks: list[str] = []
        generated_plots: list[str] = []

        for raw_file in uploaded_files or []:
            payload = _normalize_file(raw_file)
            ext = Path(payload.name).suffix.lower()

            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(payload.content)
                tmp_path = tmp.name

            try:
                if ext == ".pdf":
                    pdf_docs = _extract_pdf_text(tmp_path, payload.name)
                    documents.extend(pdf_docs)
                    if pdf_docs:
                        joined = " ".join(d.page_content for d in pdf_docs)
                        structured_blocks.append(f"Source Document ({payload.name}):\n{joined[:4000]}")

                elif ext == ".csv":
                    interpreter = CodeInterpreter(output_dir=artifact_dir, llm=llm)
                    plot_path, analysis_text = interpreter.analyze_csv(tmp_path, topic)
                    if plot_path:
                        generated_plots.append(plot_path)

                    csv_doc_content = (
                        f"Dataset: {payload.name}\nStatistical Analysis:\n{analysis_text}"
                    )
                    documents.append(
                        Document(
                            page_content=csv_doc_content,
                            metadata={"source": payload.name, "title": f"EDA: {payload.name}", "type": "csv"},
                        )
                    )
                    structured_blocks.append(csv_doc_content)

                elif ext in {".txt", ".md"}:
                    try:
                        text = payload.content.decode("utf-8")
                    except UnicodeDecodeError:
                        text = payload.content.decode("latin-1", errors="replace")
                    if text.strip():
                        documents.append(
                            Document(
                                page_content=text,
                                metadata={"source": payload.name, "title": payload.name, "type": "text"},
                            )
                        )
                        structured_blocks.append(f"Source Text ({payload.name}):\n{text[:4000]}")

                elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
                    vlm_summary = analyze_image_with_vlm(tmp_path, llm=llm)
                    if vlm_summary:
                        documents.append(
                            Document(
                                page_content=vlm_summary,
                                metadata={"source": payload.name, "title": f"Vision Analysis: {payload.name}", "type": "vision"},
                            )
                        )
                        structured_blocks.append(
                            f"Source Image ({payload.name}) — Vision Analysis:\n{vlm_summary}"
                        )
                    elif OCR_AVAILABLE and Image is not None and pytesseract is not None:
                        try:
                            ocr_text = pytesseract.image_to_string(Image.open(tmp_path)).strip()
                            if ocr_text:
                                documents.append(
                                    Document(
                                        page_content=ocr_text,
                                        metadata={"source": payload.name, "title": f"OCR: {payload.name}", "type": "ocr_image"},
                                    )
                                )
                                structured_blocks.append(
                                    f"Source Image OCR ({payload.name}):\n{ocr_text}"
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Image OCR fallback failed for %s: %s", payload.name, exc)
                else:
                    logger.warning("Skipping unsupported file extension '%s' (%s)", ext, payload.name)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        project_data = "\n\n---\n\n".join(structured_blocks)
        return documents, project_data, generated_plots
