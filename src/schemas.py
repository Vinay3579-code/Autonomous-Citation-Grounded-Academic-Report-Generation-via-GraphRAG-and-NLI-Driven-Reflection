"""Typed Pydantic domain schemas shared across pipeline, UI, storage, and FastAPI."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single grounded source citation linked to retrieved evidence."""

    number: int | None = None
    marker: str = ""
    source: str
    title: str = ""
    snippet: str = ""
    source_type: str = "document"


class ClaimVerification(BaseModel):
    """Per-sentence NLI faithfulness result."""

    sentence: str
    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)
    label: Literal["entailed", "neutral", "contradicted"] = "neutral"


class SectionEvaluation(BaseModel):
    """Detailed 4-pillar confidence audit for a generated section."""

    consistency_nli: float = Field(ge=0.0, le=1.0)
    evidence_support: float = Field(ge=0.0, le=1.0)
    citation_coverage: float = Field(ge=0.0, le=1.0)
    structural_completeness: float = Field(ge=0.0, le=1.0)
    overall_confidence: float = Field(ge=0.0, le=1.0)
    attempts: int = Field(default=1, ge=1)
    reflection_triggered: bool = False
    verified_claims: list[ClaimVerification] = Field(default_factory=list)
    verification_mode: str = "nli"


class SectionResult(BaseModel):
    """Generated content, citations, and quality audit for one report section."""

    section_id: int
    title: str
    content: str
    citations: list[Citation] = Field(default_factory=list)
    evaluation: SectionEvaluation | None = None


class GraphStats(BaseModel):
    """Summary metrics for the GraphRAG knowledge graph."""

    nodes: int = 0
    edges: int = 0
    sample_triplets: list[tuple[str, str, str]] = Field(default_factory=list)


class RunConfig(BaseModel):
    """Per-run overrides passed from Streamlit UI or FastAPI requests."""

    template: Literal["academic_project", "ieee_paper", "technical_survey"] = "academic_project"
    llm_provider: Literal["gemini", "openai_compatible", "local_hf"] | None = None
    llm_model: str | None = None
    api_key: str | None = None
    enable_web_search: bool | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_retries: int | None = Field(default=None, ge=1, le=5)
    generate_diagrams: bool = True
    selected_sections: list[str] | None = None


class ReportMetadata(BaseModel):
    """Execution telemetry and aggregate quality statistics for a generated report."""

    report_id: str
    topic: str
    template: str = "academic_project"
    model_used: str = ""
    provider_used: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    generation_time_seconds: float = 0.0
    total_chunks_indexed: int = 0
    total_unique_sources: int = 0
    average_confidence: float = 0.0
    reflection_count: int = 0
    graph_stats: GraphStats = Field(default_factory=GraphStats)


class ReportBundle(BaseModel):
    """Complete persistent artifact produced by ReportWorkflow."""

    metadata: ReportMetadata
    markdown: str
    sections: list[SectionResult] = Field(default_factory=list)
    references: list[Citation] = Field(default_factory=list)
    diagrams: dict[str, list[str]] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
