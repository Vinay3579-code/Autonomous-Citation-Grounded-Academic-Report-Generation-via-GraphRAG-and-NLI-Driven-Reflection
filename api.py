"""Production FastAPI REST Backend for Autonomous Citation-Grounded Academic Report Generation.

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Interactive Swagger docs available at:
    http://localhost:8000/docs
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import __version__
from src.config import config
from src.exporters import export_report
from src.input_processor import UploadedPayload
from src.llm_factory import LLMProviderError
from src.planner import list_templates
from src.schemas import ReportBundle, RunConfig
from src.storage import ReportStorage
from src.workflow import ReportWorkflow

app = FastAPI(
    title="Autonomous Citation-Grounded Academic Report Generator API",
    description=(
        "Production REST API powering Hybrid GraphRAG + FAISS retrieval, "
        "Sentence-Level NLI Verification & Reflection, and Multi-Format Academic Export."
    ),
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_storage() -> ReportStorage:
    return ReportStorage()


class GenerateReportRequest(BaseModel):
    """JSON payload for headless report generation."""

    topic: str = Field(..., min_length=3, max_length=300)
    template: str = Field(default="academic_project")
    llm_provider: str | None = None
    llm_model: str | None = None
    enable_web_search: bool | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_retries: int | None = Field(default=None, ge=1, le=5)
    generate_diagrams: bool = True
    selected_sections: list[str] | None = None
    text_sources: list[dict[str, str]] = Field(
        default_factory=list,
        description="Optional inline text sources as [{'name': 'notes.txt', 'content': '...'}].",
    )


def _execute_workflow(
    topic: str,
    payloads: list[UploadedPayload],
    run_config: RunConfig,
    storage: ReportStorage,
) -> ReportBundle:
    workflow = ReportWorkflow(
        topic=topic,
        uploaded_files=payloads,
        run_config=run_config,
        storage=storage,
    )
    return workflow.run(persist=True)


@app.get("/health", tags=["System"])
def health_check(storage: ReportStorage = Depends(get_storage)) -> dict[str, Any]:
    """Service liveness and active configuration summary."""
    return {
        "status": "ok",
        "version": __version__,
        "provider": config.llm_provider,
        "model": config.llm_model,
        "saved_reports": len(storage.list_reports()),
    }


@app.get("/api/v1/templates", tags=["Templates"])
def get_templates() -> dict[str, Any]:
    """List available academic report templates and their section hierarchies."""
    return {"templates": list_templates()}


@app.get("/api/v1/reports", tags=["Reports"])
def list_saved_reports(storage: ReportStorage = Depends(get_storage)) -> dict[str, Any]:
    """List metadata for all persisted generated reports."""
    items = storage.list_reports()
    return {"count": len(items), "reports": items}


@app.post("/api/v1/reports/json", response_model=ReportBundle, tags=["Reports"])
def generate_report_json(
    req: GenerateReportRequest,
    storage: ReportStorage = Depends(get_storage),
) -> ReportBundle:
    """Generate a citation-grounded report from a JSON request with optional inline text sources."""
    payloads = [
        UploadedPayload(
            name=src.get("name", f"source_{idx}.txt"),
            content=src.get("content", "").encode("utf-8"),
        )
        for idx, src in enumerate(req.text_sources, start=1)
        if src.get("content", "").strip()
    ]
    run_cfg = RunConfig(
        template=req.template,  # type: ignore[arg-type]
        llm_provider=req.llm_provider,  # type: ignore[arg-type]
        llm_model=req.llm_model,
        enable_web_search=req.enable_web_search,
        confidence_threshold=req.confidence_threshold,
        max_retries=req.max_retries,
        generate_diagrams=req.generate_diagrams,
        selected_sections=req.selected_sections,
    )
    try:
        return _execute_workflow(req.topic, payloads, run_cfg, storage)
    except LLMProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}") from exc


@app.post("/api/v1/reports", response_model=ReportBundle, tags=["Reports"])
async def generate_report_multipart(
    topic: str = Form(..., min_length=3),
    template: str = Form(default="academic_project"),
    enable_web_search: bool = Form(default=False),
    confidence_threshold: float = Form(default=0.65),
    max_retries: int = Form(default=2),
    generate_diagrams: bool = Form(default=True),
    files: list[UploadFile] = File(default=[]),
    storage: ReportStorage = Depends(get_storage),
) -> ReportBundle:
    """Generate a citation-grounded report with multipart PDF/TXT/CSV/Image file uploads."""
    payloads: list[UploadedPayload] = []
    for f in files:
        raw = await f.read()
        if raw:
            payloads.append(UploadedPayload(name=f.filename or "upload.txt", content=raw))

    run_cfg = RunConfig(
        template=template,  # type: ignore[arg-type]
        enable_web_search=enable_web_search,
        confidence_threshold=confidence_threshold,
        max_retries=max_retries,
        generate_diagrams=generate_diagrams,
    )
    try:
        return _execute_workflow(topic, payloads, run_cfg, storage)
    except LLMProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}") from exc


@app.get("/api/v1/reports/{report_id}", response_model=ReportBundle, tags=["Reports"])
def get_report(report_id: str, storage: ReportStorage = Depends(get_storage)) -> ReportBundle:
    """Fetch a complete report bundle including NLI audit metrics and citations."""
    bundle = storage.load_bundle(report_id)
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")
    return bundle


@app.get("/api/v1/reports/{report_id}/export/{fmt}", tags=["Export"])
def download_report(
    report_id: str,
    fmt: str,
    storage: ReportStorage = Depends(get_storage),
) -> Response:
    """Export a saved report as ``docx``, ``pdf``, ``tex``, ``md``, or ``json``."""
    bundle = storage.load_bundle(report_id)
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")
    try:
        data, mime, ext = export_report(bundle, fmt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", bundle.metadata.topic).strip("_")[:50] or report_id
    return Response(
        content=data,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{slug}.{ext}"'},
    )


@app.delete("/api/v1/reports/{report_id}", tags=["Reports"])
def delete_report(report_id: str, storage: ReportStorage = Depends(get_storage)) -> dict[str, Any]:
    """Delete a persisted report and its generated diagrams."""
    deleted = storage.delete_report(report_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")
    return {"deleted": True, "report_id": report_id}
