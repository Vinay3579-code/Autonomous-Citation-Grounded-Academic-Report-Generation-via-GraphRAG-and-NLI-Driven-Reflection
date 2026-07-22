import json
import re

try:
    import networkx as nx
    GRAPH_AVAILABLE = True
except ImportError:
    GRAPH_AVAILABLE = False
    print("WARNING: networkx not installed. GraphRAG disabled. Run 'pip install networkx'")

from src.llm_factory import get_llm, format_chat_prompt

class GraphKnowledgeBase:
    """
    Knowledge Graph Builder and Retriever for GraphRAG.
    Extracts entities and relationships from documents to build a logical graph.
    """
    def __init__(self):
        self.graph = nx.DiGraph() if GRAPH_AVAILABLE else None
        
    def _extract_triplets(self, text: str) -> list:
        """Prompts LLM to extract (Entity, Relationship, Entity) triplets."""
        llm = get_llm()
        if not llm or not GRAPH_AVAILABLE:
            return []
            
        system_msg = "You are a Knowledge Graph extractor. Output ONLY a valid JSON list of triplets: [[\"Entity 1\", \"Relationship\", \"Entity 2\"]]. Do not include markdown."
        
        # Limit text to avoid overwhelming context window for extraction
        truncated_text = text[:800]
        user_msg = f"Extract 3-5 key entity-relationship triplets from this text:\n\n{truncated_text}"
        
        prompt = format_chat_prompt(system_msg, user_msg)
        try:
            response = llm(prompt)
            match = re.search(r'\[(.*)\]', response, re.DOTALL)
            if match:
                # Naive JSON parse
                triplets_raw = json.loads('[' + match.group(1) + ']')
                # Validate shape
                valid_triplets = [t for t in triplets_raw if isinstance(t, list) and len(t) == 3]
                return valid_triplets
        except Exception as e:
            # Silently fail for individual chunks to avoid spamming console
            pass
            
        return []

    def build_graph(self, documents: list):
        """Builds the in-memory NetworkX graph from a list of document chunks."""
        if not GRAPH_AVAILABLE: return
        
        print(f"[GraphRAG] Extracting Knowledge Graph from {min(len(documents), 10)} chunks (limited for speed)...")
        
        # Only process a subset of chunks to avoid taking hours on local hardware
        for i, doc in enumerate(documents[:10]):
            triplets = self._extract_triplets(doc.page_content)
            for t in triplets:
                e1, rel, e2 = str(t[0]).strip(), str(t[1]).strip(), str(t[2]).strip()
                if e1 and e2:
                    self.graph.add_edge(e1, e2, relation=rel)
                    
        print(f"[GraphRAG] Built Knowledge Graph with {self.graph.number_of_nodes()} Nodes and {self.graph.number_of_edges()} Edges.")

    def query_graph(self, query: str) -> str:
        """Retrieves logical paths related to the query keywords from the graph."""
        if not GRAPH_AVAILABLE or not self.graph or self.graph.number_of_nodes() == 0:
            return ""
            
        # Very simple keyword matching to find starting nodes
        keywords = set(re.findall(r'\b\w{4,}\b', query.lower()))
        matched_nodes = []
        for node in self.graph.nodes():
            if any(k in str(node).lower() for k in keywords):
                matched_nodes.append(node)
                
        if not matched_nodes:
            return ""
            
        paths = []
        # Extract 1-hop relationships for matched nodes
        for node in matched_nodes[:5]: # Limit to top 5 matches
            for neighbor in self.graph.successors(node):
                edge_data = self.graph.get_edge_data(node, neighbor)
                rel = edge_data.get('relation', 'is related to')
                paths.append(f"[{node}] -> ({rel}) -> [{neighbor}]")
                
            for predecessor in self.graph.predecessors(node):
                edge_data = self.graph.get_edge_data(predecessor, node)
                rel = edge_data.get('relation', 'is related to')
                paths.append(f"[{predecessor}] -> ({rel}) -> [{node}]")
                
        # Deduplicate and format
        unique_paths = list(set(paths))
        if unique_paths:
            return "Knowledge Graph Logical Paths:\n" + "\n".join(unique_paths[:10])
        return ""
