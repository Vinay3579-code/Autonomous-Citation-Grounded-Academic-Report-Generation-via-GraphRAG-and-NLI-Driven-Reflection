import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from src.config import config
from src.graph_builder import GraphKnowledgeBase

# Initialize embeddings (BGE as per architecture)
print(f"Loading Embedding Model: {config.EMBEDDING_MODEL}")
embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

# Initialize Reranker
print(f"Loading Reranker Model: {config.RERANKER_MODEL}")
reranker = CrossEncoder(config.RERANKER_MODEL, max_length=512)

def initialize_kb(documents: list[Document]):
    """
    Initializes a local FAISS vector store AND the Graph Knowledge Base for a specific session.
    """
    vectorstore = None
    graph_kb = GraphKnowledgeBase()
            
    if documents:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
        chunks = text_splitter.split_documents(documents)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # Build Graph
        graph_kb.build_graph(chunks)
        
        return vectorstore, graph_kb
    return None, None

def generate_queries(section_title: str, section_desc: str, project_data: str) -> list[str]:
    """
    Deterministic Query Generator Module.
    Creates search queries directly from section metadata.
    """
    queries = []
    queries.append(section_title)
    
    desc_keywords = section_desc.split()[:8]
    queries.append(f"{section_title} {' '.join(desc_keywords)}")
    
    queries.append(f"{section_title} academic research survey")
    
    return queries[:3]

def retrieve(queries: list[str], vectorstore=None, graph_kb=None) -> list[Document]:
    """
    Retrieves documents using FAISS + BGE embeddings + CrossEncoder Reranking.
    Web search is only attempted if ENABLE_WEB_SEARCH=true in config.
    """
    all_chunks = []
    
    # Primary: Search from local knowledge base and Graph
    if vectorstore is not None:
        for q in queries:
            # 1. Semantic Vector Search
            results = vectorstore.similarity_search(q, k=config.TOP_K_RETRIEVAL)
            all_chunks.extend(results)
            
            # 2. GraphRAG Logical Extraction
            if graph_kb is not None:
                graph_context = graph_kb.query_graph(q)
                if graph_context:
                    graph_doc = Document(
                        page_content=graph_context, 
                        metadata={"source": "Graph Knowledge Base", "type": "Logical Path"}
                    )
                    all_chunks.append(graph_doc)
    
    # Web search - supplement local results when enabled
    if config.ENABLE_WEB_SEARCH:
        try:
            from duckduckgo_search import DDGS
            ddgs = DDGS(timeout=5)
            for q in queries:
                try:
                    results = ddgs.text(q, max_results=3)
                    for r in results:
                        doc = Document(
                            page_content=r.get("body", ""),
                            metadata={
                                "source": r.get("href", ""),
                                "title": r.get("title", "Web Source")
                            }
                        )
                        all_chunks.append(doc)
                except Exception:
                    break
        except ImportError:
            pass
                
    # Deduplicate before reranking
    seen = set()
    unique_chunks = []
    for chunk in all_chunks:
        if chunk.page_content not in seen:
            seen.add(chunk.page_content)
            unique_chunks.append(chunk)

    if not unique_chunks:
        return []

    # Reranking Layer (CrossEncoder)
    try:
        primary_query = queries[0]
        pairs = [[primary_query, doc.page_content] for doc in unique_chunks]
        scores = reranker.predict(pairs)
        
        doc_score_pairs = list(zip(unique_chunks, scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        
        reranked_chunks = [doc for doc, score in doc_score_pairs[:config.TOP_K_RERANK]]
        return reranked_chunks
    except Exception as e:
        print(f"Reranking Error: {e}")
        return unique_chunks[:config.TOP_K_RERANK]
