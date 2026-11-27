"""Integration tests for the FastAPI REST API routes, OpenAPI schema, and exports."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

import api
from src.evaluator import Evaluator
from src.schemas import ReportBundle, RunConfig
from src.workflow import ReportWorkflow
from tests.conftest import FakeLLMClient


def test_fastapi_openapi_schema_registers_all_routes() -> None:
    schema = api.app.openapi()
    paths = schema["paths"]
    assert "/health" in paths
    assert "/api/v1/templates" in paths
    assert "/api/v1/reports" in paths
    assert "/api/v1/reports/json" in paths
    assert "/api/v1/reports/{report_id}" in paths
    assert "/api/v1/reports/{report_id}/export/{fmt}" in paths


def test_fastapi_endpoints_end_to_end(temp_storage, monkeypatch) -> None:
    fake_llm = FakeLLMClient()
    eval_inst = Evaluator(enable_nli_model=False)

    def _mock_execute(topic, payloads, run_config: RunConfig, storage) -> ReportBundle:
        wf = ReportWorkflow(
            topic=topic,
            uploaded_files=payloads,
            run_config=run_config,
            llm=fake_llm,
            evaluator_instance=eval_inst,
            storage=storage,
            use_dense_embeddings=False,
            use_cross_encoder=False,
        )
        return wf.run(persist=True)

    monkeypatch.setattr(api, "_execute_workflow", _mock_execute)

    # 1. Health
    health = api.health_check(storage=temp_storage)
    assert health["status"] == "ok"

    # 2. Templates
    tpls = api.get_templates()
    assert len(tpls["templates"]) == 3

    # 3. Generate JSON report
    req = api.GenerateReportRequest(
        topic="GraphRAG NLI Verification Study",
        template="ieee_paper",
        selected_sections=["Abstract", "Methodology"],
        generate_diagrams=True,
        text_sources=[
            {
                "name": "study.txt",
                "content": "GraphRAG combines dense retrieval with entity graphs and DeBERTa NLI verification.",
            }
        ],
    )
    bundle = api.generate_report_json(req, storage=temp_storage)
    rid = bundle.metadata.report_id
    assert bundle.metadata.total_unique_sources >= 1

    # 4. List & Get
    listed = api.list_saved_reports(storage=temp_storage)
    assert listed["count"] == 1

    fetched = api.get_report(rid, storage=temp_storage)
    assert fetched.metadata.report_id == rid

    # 5. Export in all 5 formats
    for fmt in ("docx", "pdf", "tex", "md", "json"):
        resp = api.download_report(rid, fmt, storage=temp_storage)
        assert resp.status_code == 200
        assert len(resp.body) > 20

    # 6. Delete & confirm 404
    deleted = api.delete_report(rid, storage=temp_storage)
    assert deleted["deleted"] is True

    with pytest.raises(HTTPException) as exc_info:
        api.get_report(rid, storage=temp_storage)
    assert exc_info.value.status_code == 404
