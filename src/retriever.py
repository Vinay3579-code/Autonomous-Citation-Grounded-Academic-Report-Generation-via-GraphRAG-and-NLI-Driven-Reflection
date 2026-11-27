"""Hybrid Retrieval Engine: Lazy-loaded BGE + FAISS dense search, GraphRAG, and CrossEncoder reranking."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document

from src.config import config, get_logger
from src.graph_builder import GraphKnowledgeBase
from src.llm_factory import BaseLLMClient

logger = get_logger(__name__)

# Lazy singletons (never downloaded/loaded on module import)
_embeddings_singleton: Any = None
_reranker_singleton: Any = None
_embeddings_failed: bool = False
_reranker_failed: bool = False


def _get_embeddings() -> Any | None:
    """Lazily initialize HuggingFace BGE embeddings."""
    global _embeddings_singleton, _embeddings_failed
    if _embeddings_singleton is not None:
        return _embeddings_singleton
    if _embeddings_failed:
        return None
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        logger.info("Loading embedding model: %s", config.embedding_model)
        _embeddings_singleton = HuggingFaceEmbeddings(model_name=config.embedding_model)
        return _embeddings_singleton
    except Exception as exc:  # noqa: BLE001
        logger.warning("Dense embedding model unavailable (%s); falling back to lexical retrieval.", exc)
        _embeddings_failed = True
        return None


def _get_reranker() -> Any | None:
    """Lazily initialize CrossEncoder reranker."""
    global _reranker_singleton, _reranker_failed
    if _reranker_singleton is not None:
        return _reranker_singleton
    if _reranker_failed:
        return None
    try:
        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker model: %s", config.reranker_model)
        _reranker_singleton = CrossEncoder(config.reranker_model, max_length=512)
        return _reranker_singleton
    except Exception as exc:  # noqa: BLE001
        logger.warning("CrossEncoder reranker unavailable (%s); falling back to lexical scoring.", exc)
        _reranker_failed = True
        return None


def _split_documents(documents: list[Document]) -> list[Document]:
    """Chunk documents using LangChain splitter with a pure-Python fallback."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        return splitter.split_documents(documents)
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
            return splitter.split_documents(documents)
        except ImportError:
            pass

    # Pure-Python deterministic sliding-window chunker
    chunks: list[Document] = []
    step = max(1, config.chunk_size - config.chunk_overlap)
    for doc in documents:
        text = doc.page_content or ""
        if len(text) <= config.chunk_size:
            chunks.append(doc)
            continue
        for start in range(0, len(text), step):
            piece = text[start : start + config.chunk_size].strip()
            if piece:
                chunks.append(Document(page_content=piece, metadata=dict(doc.metadata)))
    return chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]{2,}\b", text.lower())


class LexicalFallbackStore:
    """Lightweight BM25-style fallback vector store when FAISS/HF models are offline."""

    def __init__(self, chunks: list[Document]) -> None:
        self.chunks = chunks
        self._doc_tokens = [_tokenize(c.page_content) for c in chunks]
        self._doc_freqs: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for tok in set(tokens):
                self._doc_freqs[tok] += 1
        self._avg_len = (
            sum(len(t) for t in self._doc_tokens) / max(len(self._doc_tokens), 1)
        )

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return self.chunks[:k]

        n_docs = len(self.chunks)
        scored: list[tuple[float, int]] = []
        for idx, tokens in enumerate(self._doc_tokens):
            if not tokens:
                continue
            tf = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                df = self._doc_freqs.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[qt]
                denom = freq + 1.5 * (1.0 - 0.75 + 0.75 * (doc_len / max(self._avg_len, 1.0)))
                score += idf * (freq * 2.5) / max(denom, 1e-6)
            scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [self.chunks[idx] for _, idx in scored[:k]]


def _lexical_rerank_score(query: str, text: str) -> float:
    q_terms = set(_tokenize(query))
    t_terms = set(_tokenize(text))
    if not q_terms or not t_terms:
        return 0.0
    return len(q_terms & t_terms) / len(q_terms)


def initialize_kb(
    documents: list[Document],
    *,
    llm: BaseLLMClient | None = None,
    use_dense_embeddings: bool = True,
) -> tuple[Any | None, GraphKnowledgeBase | None, int]:
    """Build both the FAISS (or lexical fallback) vector index and GraphRAG knowledge base."""
    if not documents:
        return None, None, 0

    chunks = _split_documents(documents)
    if not chunks:
        return None, None, 0

    vectorstore: Any = None
    if use_dense_embeddings:
        embeddings = _get_embeddings()
        if embeddings is not None:
            try:
                from langchain_community.vectorstores import FAISS

                vectorstore = FAISS.from_documents(chunks, embeddings)
                logger.info("Initialized FAISS index with %d chunks.", len(chunks))
            except Exception as exc:  # noqa: BLE001
                logger.warning("FAISS indexing failed (%s); using LexicalFallbackStore.", exc)

    if vectorstore is None:
        vectorstore = LexicalFallbackStore(chunks)
        logger.info("Initialized LexicalFallbackStore with %d chunks.", len(chunks))

    graph_kb = GraphKnowledgeBase(llm=llm)
    graph_kb.build_graph(chunks)
    return vectorstore, graph_kb, len(chunks)


def generate_queries(section_title: str, section_desc: str, topic: str = "") -> list[str]:
    """Generate targeted retrieval queries for a report section."""
    clean_desc = " ".join(section_desc.split()[:10])
    queries = [
        f"{topic} {section_title}".strip(),
        f"{section_title} {clean_desc}".strip(),
        f"{topic} {section_title} empirical findings methodology".strip(),
    ]
    # Deduplicate preserving order
    return list(dict.fromkeys(q for q in queries if q))


def reformulate_queries(
    existing_queries: list[str],
    topic: str,
    section_title: str,
    llm: BaseLLMClient | None = None,
) -> list[str]:
    """Expand/reformulate search queries during the NLI Reflection Loop."""
    additions: list[str] = [
        f"{topic} {section_title} experimental results benchmark comparison",
        f"{topic} {section_title} limitations architecture analysis",
    ]
    if llm is not None:
        try:
            resp = llm.generate(
                "Output 2 concise academic search queries, one per line. No numbering or bullets.",
                f"Generate 2 diverse search queries to find stronger factual evidence for "
                f"section '{section_title}' of an academic report on '{topic}'.",
                temperature=0.3,
                max_output_tokens=120,
            )
            llm_queries = [line.strip("-•1234567890. ") for line in resp.splitlines() if line.strip()]
            additions = llm_queries[:2] + additions
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM query reformulation fallback: %s", exc)

    return list(dict.fromkeys(existing_queries + additions))


def retrieve(
    queries: list[str],
    vectorstore: Any = None,
    graph_kb: GraphKnowledgeBase | None = None,
    *,
    enable_web_search: bool | None = None,
    use_cross_encoder: bool = True,
) -> list[Document]:
    """Hybrid retrieval fusing dense FAISS chunks, GraphRAG multi-hop paths, optional web search, and reranking."""
    all_chunks: list[Document] = []

    if vectorstore is not None:
        for query in queries:
            try:
                results = vectorstore.similarity_search(query, k=config.top_k_retrieval)
                all_chunks.extend(results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Vector search failed for '%s': %s", query, exc)

            if graph_kb is not None:
                graph_context = graph_kb.query_graph(query)
                if graph_context:
                    all_chunks.append(
                        Document(
                            page_content=graph_context,
                            metadata={
                                "source": "GraphRAG Knowledge Base",
                                "title": "GraphRAG Entity-Relation Paths",
                                "type": "graph",
                            },
                        )
                    )

    web_enabled = config.enable_web_search if enable_web_search is None else enable_web_search
    if web_enabled:
        try:
            from duckduckgo_search import DDGS

            with DDGS(timeout=8) as ddgs:
                for query in queries[:2]:
                    try:
                        results = list(ddgs.text(query, max_results=3))
                        for item in results:
                            body = item.get("body", "").strip()
                            if not body:
                                continue
                            all_chunks.append(
                                Document(
                                    page_content=body,
                                    metadata={
                                        "source": item.get("href", "Web Search"),
                                        "title": item.get("title", "Web Source"),
                                        "type": "web",
                                    },
                                )
                            )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("DuckDuckGo query '%s' failed: %s", query, exc)
                        break
        except ImportError:
            logger.debug("duckduckgo-search not installed; skipping web supplement.")

    # Deduplicate by normalized content
    seen: set[str] = set()
    unique_chunks: list[Document] = []
    for chunk in all_chunks:
        key = chunk.page_content.strip()
        if key and key not in seen:
            seen.add(key)
            unique_chunks.append(chunk)

    if not unique_chunks:
        return []

    primary_query = queries[0] if queries else ""
    reranker = _get_reranker() if use_cross_encoder else None

    if reranker is not None:
        try:
            pairs = [[primary_query, doc.page_content] for doc in unique_chunks]
            scores = reranker.predict(pairs)
            ranked = sorted(
                zip(unique_chunks, scores, strict=False),
                key=lambda pair: float(pair[1]),
                reverse=True,
            )
            return [doc for doc, _ in ranked[: config.top_k_rerank]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("CrossEncoder reranking failed (%s); falling back to lexical rank.", exc)

    ranked_lexical = sorted(
        unique_chunks,
        key=lambda doc: _lexical_rerank_score(primary_query, doc.page_content),
        reverse=True,
    )
    return ranked_lexical[: config.top_k_rerank]
