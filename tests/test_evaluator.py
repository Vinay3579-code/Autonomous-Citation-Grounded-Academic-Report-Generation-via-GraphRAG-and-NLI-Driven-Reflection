"""Unit tests for sentence-level NLI Evaluator and dynamic label resolution."""

from langchain_core.documents import Document

from src.evaluator import Evaluator, resolve_nli_label_indices
from src.schemas import Citation


def test_resolve_nli_label_indices_standard_mnli() -> None:
    mapping = resolve_nli_label_indices({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"})
    assert mapping == {"contradiction": 0, "neutral": 1, "entailment": 2}


def test_resolve_nli_label_indices_scifact_or_reversed_order() -> None:
    mapping = resolve_nli_label_indices({0: "ENTAILMENT", 1: "CONTRADICTION", 2: "NEUTRAL"})
    assert mapping == {"entailment": 0, "contradiction": 1, "neutral": 2}

    scifact = resolve_nli_label_indices({0: "REFUTES", 1: "NOT_ENOUGH_INFO", 2: "SUPPORTS"})
    assert scifact == {"contradiction": 0, "neutral": 1, "entailment": 2}


def test_evaluator_lexical_fallback_rewards_grounded_text() -> None:
    ev = Evaluator(enable_nli_model=False)
    docs = [
        Document(
            page_content="GraphRAG combines dense FAISS vector search with NetworkX entity relationships to improve citation recall.",
            metadata={"source": "paper1.pdf"},
        ),
        Document(
            page_content="DeBERTa MNLI evaluates claim entailment and flags contradictions during reflection loops.",
            metadata={"source": "paper2.pdf"},
        ),
    ]
    grounded_text = (
        "GraphRAG combines dense FAISS vector search with NetworkX entity relationships to improve citation recall [1]. "
        "Furthermore, DeBERTa MNLI evaluates claim entailment and flags contradictions during reflection loops [2]. "
        "Together, these complementary mechanisms strengthen factual grounding across long academic manuscripts [1]."
    )
    citations = [
        Citation(number=1, marker="[1]", source="paper1.pdf", title="Paper 1"),
        Citation(number=2, marker="[2]", source="paper2.pdf", title="Paper 2"),
    ]

    result = ev.evaluate_detailed(grounded_text, docs, citations)
    assert result.verification_mode == "lexical_fallback"
    assert result.evidence_support == 1.0
    assert result.citation_coverage == 1.0
    assert result.structural_completeness == 1.0
    assert result.overall_confidence >= 0.75
    assert len(result.verified_claims) == 3


def test_evaluator_penalizes_short_uncited_draft() -> None:
    ev = Evaluator(enable_nli_model=False)
    docs = [Document(page_content="Quantum error correction requires surface codes.", metadata={"source": "q.pdf"})]
    result = ev.evaluate_detailed("Short unrelated text.", docs, [])
    assert result.structural_completeness == 0.0
    assert result.evidence_support == 0.0
    assert result.overall_confidence < 0.65
