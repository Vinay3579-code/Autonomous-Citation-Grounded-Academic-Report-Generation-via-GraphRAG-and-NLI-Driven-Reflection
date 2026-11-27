"""Shared pytest fixtures and deterministic offline mock LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.llm_factory import BaseLLMClient
from src.storage import ReportStorage


class FakeLLMClient(BaseLLMClient):
    """Deterministic mock LLM for fast, offline CI testing."""

    provider_name = "mock"
    model_name = "mock-gemini-2.5-flash"

    def __init__(self, low_quality_first_call: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self.low_quality_first_call = low_quality_first_call
        self._prose_calls = 0

    def generate(
        self,
        system_msg: str,
        user_msg: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        self.calls.append((system_msg, user_msg))

        # 1. Knowledge Graph triplet extraction
        if "Knowledge Graph extractor" in system_msg:
            return json.dumps(
                [
                    ["GraphRAG", "improves", "Multi-Hop Retrieval"],
                    ["DeBERTa NLI", "verifies", "Factual Consistency"],
                    ["FAISS", "indexes", "BGE Embeddings"],
                ]
            )

        # 2. Diagram dynamic label generation
        if "JSON array of concise 2-4 word strings" in system_msg:
            m = re.search(r"exactly (\d+)", user_msg)
            count = int(m.group(1)) if m else 8
            return json.dumps([f"Stage {i + 1} Node" for i in range(count)])

        # 3. Query reformulation
        if "Output 2 concise academic search queries" in system_msg:
            return "graphrag nli faithfulness benchmark\ncitation grounded reflection ablation"

        # 4. Section prose generation
        self._prose_calls += 1
        if self.low_quality_first_call and self._prose_calls == 1:
            return "Too short."

        if "Markdown table" in user_msg:
            return (
                "Empirical evaluation demonstrates strong factual grounding across benchmarks [1].\n\n"
                "| Metric | Baseline RAG | GraphRAG + NLI |\n"
                "| :--- | :---: | :---: |\n"
                "| Faithfulness | 0.72 | 0.91 |\n"
                "| Citation Precision | 0.68 | 0.94 |"
            )

        if "bulleted list" in user_msg:
            return (
                "- **Hybrid Retrieval**: Combines dense FAISS vectors with multi-hop GraphRAG paths [1].\n"
                "- **NLI Verification**: Audits sentence-level factual consistency against retrieved evidence [1].\n"
                "- **Reflection Loop**: Automatically reformulates queries when confidence falls below threshold [1]."
            )

        return (
            "Hybrid GraphRAG combines dense BGE vector retrieval with structured entity-relationship traversal "
            "to surface multi-hop evidence across academic corpora [1]. "
            "Sentence-level DeBERTa NLI verification systematically audits generated claims against source excerpts "
            "to reduce unsupported assertions and hallucinations [1]. "
            "When overall confidence falls below the configured threshold, the reflection controller reformulates "
            "queries and regenerates higher-faithfulness prose with grounded citations [1]."
        )

    def analyze_image(self, image_path: str | Path, prompt: str) -> str:
        return "The uploaded figure illustrates a steady improvement in NLI faithfulness over epochs."


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def temp_storage(tmp_path: Path) -> ReportStorage:
    return ReportStorage(base_dir=tmp_path / "history")
