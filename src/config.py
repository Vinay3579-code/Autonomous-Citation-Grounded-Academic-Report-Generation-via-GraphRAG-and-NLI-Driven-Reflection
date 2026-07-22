import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # LLM Settings
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash-latest")
    
    # Retrieval Settings
    # Updated to BGE embeddings as per architecture
    EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5" # Using small for local performance, scale to large for production
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2" # Recommended lightweight reranker
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K_RETRIEVAL = 5 # Retrieve more for reranking
    TOP_K_RERANK = 3 # Keep top 3 after reranking
    
    # NLI Evaluation Settings
    NLI_MODEL = "microsoft/deberta-base-mnli"
    CONFIDENCE_THRESHOLD = 0.6  
    
    # Reflection Settings
    MAX_RETRIES = 2
    
    # Network Settings
    # Set to True only if the machine has internet access (DGX servers typically don't)
    ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true"
    
config = Config()
