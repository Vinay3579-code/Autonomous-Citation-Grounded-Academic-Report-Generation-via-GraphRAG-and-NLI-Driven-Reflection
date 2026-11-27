"""Unit tests for citation-grounded section generator and output hygiene."""

from langchain_core.documents import Document

from src.generator import clean_output, generate_section_content


def test_clean_output_preserves_valid_citations_and_strips_hallucinations() -> None:
    raw = (
        "<|im_start|>assistant\n"
        "GraphRAG improves multi-hop reasoning [1] over baseline models [99] (Smith et al., 2021). "
        "It uses \\textbf{DeBERTa} for NLI verification [2] [citation needed].\n"
        "| Model | Score |\n"
        "| --- | --- |\n"
        "| GraphRAG | 0.92 |"
    )
    cleaned = clean_output(raw, valid_markers={"[1]", "[2]"})
    assert "[1]" in cleaned
    assert "[2]" in cleaned
    assert "[99]" not in cleaned
    assert "Smith et al." not in cleaned
    assert "citation needed" not in cleaned
    assert "\\textbf" not in cleaned
    assert "DeBERTa" in cleaned
    assert "| GraphRAG | 0.92 |" in cleaned


def test_generate_section_content_grounds_markers(fake_llm) -> None:
    docs = [
        Document(
            page_content="GraphRAG integrates vector retrieval with structured knowledge graphs.",
            metadata={"source": "graphrag.pdf", "title": "GraphRAG Survey"},
        )
    ]
    content, citations = generate_section_content(
        overall_topic="GraphRAG Systems",
        section_title="Introduction",
        section_desc="Introduce the domain.",
        context_docs=docs,
        project_data="Sample project context.",
        llm=fake_llm,
    )
    assert "[1]" in content
    assert len(citations) == 1
    assert citations[0].source == "graphrag.pdf"
