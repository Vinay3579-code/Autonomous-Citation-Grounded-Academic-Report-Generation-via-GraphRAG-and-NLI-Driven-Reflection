"""GraphRAG Knowledge Graph construction and multi-hop relational retrieval."""

from __future__ import annotations

import json
import re
from collections import deque
from typing import Any

from src.config import config, get_logger
from src.llm_factory import BaseLLMClient, get_llm
from src.schemas import GraphStats

logger = get_logger(__name__)

try:
    import networkx as nx

    GRAPH_AVAILABLE = True
except ImportError:
    nx = None  # type: ignore[assignment]
    GRAPH_AVAILABLE = False
    logger.warning("networkx not installed; GraphRAG features will be disabled.")


def _parse_triplets_json(raw_text: str) -> list[tuple[str, str, str]]:
    """Safely parse a JSON array of 3-element entity-relation-entity triplets."""
    if not raw_text:
        return []
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not match:
        return []

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    triplets: list[tuple[str, str, str]] = []
    if not isinstance(parsed, list):
        return triplets

    for item in parsed:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            e1, rel, e2 = (str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip())
            if e1 and rel and e2 and e1.lower() != e2.lower():
                triplets.append((e1, rel, e2))
    return triplets


class GraphKnowledgeBase:
    """In-memory directed knowledge graph supporting LLM triplet extraction and multi-hop BFS."""

    def __init__(self, llm: BaseLLMClient | None = None) -> None:
        self.graph: Any = nx.DiGraph() if GRAPH_AVAILABLE else None
        self._llm = llm

    def _get_client(self) -> BaseLLMClient | None:
        if self._llm is not None:
            return self._llm
        try:
            self._llm = get_llm()
            return self._llm
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM unavailable for GraphRAG extraction: %s", exc)
            return None

    def _extract_triplets(self, text: str) -> list[tuple[str, str, str]]:
        """Prompt the LLM to extract structured (Subject, Predicate, Object) triplets."""
        client = self._get_client()
        if client is None or not GRAPH_AVAILABLE:
            return []

        system_msg = (
            "You are a precise academic Knowledge Graph extractor. "
            'Output ONLY a valid JSON array of triplets: [["Entity 1", "Relationship", "Entity 2"]]. '
            "No markdown fences, no commentary."
        )
        user_msg = (
            "Extract 3 to 5 high-signal scientific/technical entity-relationship triplets "
            f"from the following excerpt:\n\n{text[:1000]}"
        )
        try:
            response = client.generate(system_msg, user_msg, temperature=0.0, max_output_tokens=400)
            return _parse_triplets_json(response)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Triplet extraction skipped for chunk: %s", exc)
            return []

    def add_triplet(self, head: str, relation: str, tail: str, source: str = "") -> None:
        """Insert a single directed labeled edge into the knowledge graph."""
        if not GRAPH_AVAILABLE or self.graph is None:
            return
        head_clean, rel_clean, tail_clean = head.strip(), relation.strip(), tail.strip()
        if head_clean and rel_clean and tail_clean:
            self.graph.add_edge(head_clean, tail_clean, relation=rel_clean, source=source)

    def build_graph(self, documents: list[Any], max_chunks: int | None = None) -> GraphStats:
        """Populate the knowledge graph from document chunks."""
        if not GRAPH_AVAILABLE or self.graph is None or not documents:
            return self.get_stats()

        limit = max_chunks or config.graph_max_chunks
        selected = documents[:limit]
        logger.info("[GraphRAG] Extracting knowledge graph from %d chunks...", len(selected))

        for doc in selected:
            content = getattr(doc, "page_content", str(doc))
            source = getattr(doc, "metadata", {}).get("source", "Document")
            triplets = self._extract_triplets(content)
            for e1, rel, e2 in triplets:
                self.add_triplet(e1, rel, e2, source=source)

        stats = self.get_stats()
        logger.info("[GraphRAG] Built graph with %d nodes and %d edges.", stats.nodes, stats.edges)
        return stats

    def query_graph(self, query: str, max_hops: int | None = None, max_paths: int = 12) -> str:
        """Retrieve multi-hop relational paths matching query terms via bounded BFS."""
        if not GRAPH_AVAILABLE or self.graph is None or self.graph.number_of_nodes() == 0:
            return ""

        hops = max_hops or config.graph_max_hops
        keywords = {w for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower())}
        if not keywords:
            return ""

        scored_nodes: list[tuple[int, str]] = []
        for node in self.graph.nodes():
            node_lower = str(node).lower()
            score = sum(1 for kw in keywords if kw in node_lower)
            if score > 0:
                scored_nodes.append((score, str(node)))

        if not scored_nodes:
            return ""

        scored_nodes.sort(key=lambda item: item[0], reverse=True)
        seed_nodes = [node for _, node in scored_nodes[:5]]

        paths: list[str] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for seed in seed_nodes:
            queue: deque[tuple[str, int]] = deque([(seed, 0)])
            visited = {seed}

            while queue and len(paths) < max_paths:
                current, depth = queue.popleft()
                if depth >= hops:
                    continue

                for neighbor in self.graph.successors(current):
                    rel = self.graph.get_edge_data(current, neighbor).get("relation", "relates to")
                    edge_key = (str(current), str(rel), str(neighbor))
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        paths.append(f"[{current}] -({rel})-> [{neighbor}]")
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, depth + 1))

                for pred in self.graph.predecessors(current):
                    rel = self.graph.get_edge_data(pred, current).get("relation", "relates to")
                    edge_key = (str(pred), str(rel), str(current))
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        paths.append(f"[{pred}] -({rel})-> [{current}]")
                    if pred not in visited:
                        visited.add(pred)
                        queue.append((pred, depth + 1))

        if not paths:
            return ""
        return "Knowledge Graph Relational Paths:\n" + "\n".join(paths[:max_paths])

    def get_stats(self, sample_limit: int = 8) -> GraphStats:
        """Return summary counts and sample triplets for UI/API telemetry."""
        if not GRAPH_AVAILABLE or self.graph is None:
            return GraphStats()
        sample: list[tuple[str, str, str]] = []
        for u, v, data in list(self.graph.edges(data=True))[:sample_limit]:
            sample.append((str(u), str(data.get("relation", "relates to")), str(v)))
        return GraphStats(
            nodes=self.graph.number_of_nodes(),
            edges=self.graph.number_of_edges(),
            sample_triplets=sample,
        )
