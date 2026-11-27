"""Unit tests for GraphRAG knowledge graph builder and multi-hop BFS retrieval."""

from langchain_core.documents import Document

from src.graph_builder import GraphKnowledgeBase, _parse_triplets_json


def test_parse_triplets_json_handles_markdown_fences() -> None:
    raw = '```json\n[["FAISS", "stores", "Embeddings"], ["DeBERTa", "checks", "Entailment"]]\n```'
    triplets = _parse_triplets_json(raw)
    assert triplets == [
        ("FAISS", "stores", "Embeddings"),
        ("DeBERTa", "checks", "Entailment"),
    ]


def test_parse_triplets_ignores_invalid_and_self_loops() -> None:
    raw = '[["A", "rel", "A"], ["Valid", "links", "Target"], ["OnlyTwo", "items"]]'
    assert _parse_triplets_json(raw) == [("Valid", "links", "Target")]


def test_build_graph_and_multihop_query(fake_llm) -> None:
    kb = GraphKnowledgeBase(llm=fake_llm)
    docs = [
        Document(
            page_content="GraphRAG improves Multi-Hop Retrieval using FAISS and DeBERTa NLI.",
            metadata={"source": "paper.pdf"},
        )
    ]
    stats = kb.build_graph(docs)
    assert stats.nodes >= 4
    assert stats.edges >= 3

    # Add a 2-hop chain manually to verify BFS traversal
    kb.add_triplet("Multi-Hop Retrieval", "reduces", "Hallucination Rate")
    context = kb.query_graph("How does GraphRAG help?", max_hops=2)
    assert "GraphRAG" in context
    assert "Multi-Hop Retrieval" in context
    assert "Hallucination Rate" in context
