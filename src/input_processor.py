import os
import tempfile
import json
import sqlite3
import time
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from src.code_interpreter import CodeInterpreter
from src.llm_factory import analyze_image_with_vlm

# --- SQLite Cache Setup for Web Search ---
CACHE_DB = "search_cache.db"

def init_cache():
    conn = sqlite3.connect(CACHE_DB)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS web_cache 
                 (query TEXT PRIMARY KEY, result TEXT, timestamp REAL)''')
    conn.commit()
    conn.close()

init_cache()

def get_cached_search(query: str, max_age_seconds=86400):
    conn = sqlite3.connect(CACHE_DB)
    c = conn.cursor()
    c.execute("SELECT result, timestamp FROM web_cache WHERE query=?", (query,))
    row = c.fetchone()
    conn.close()
    
    if row:
        result, timestamp = row
        if time.time() - timestamp < max_age_seconds:
            return json.loads(result)
    return None

def save_to_cache(query: str, results: list):
    conn = sqlite3.connect(CACHE_DB)
    c = conn.cursor()
    c.execute("REPLACE INTO web_cache (query, result, timestamp) VALUES (?, ?, ?)", 
              (query, json.dumps(results), time.time()))
    conn.commit()
    conn.close()


try:
    from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False
    print("WARNING: duckduckgo-search not installed. Live web grounding disabled.")

try:
    from pdf2image import convert_from_path
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("WARNING: pytesseract or pdf2image not installed. OCR fallbackdisabled.")

# For Images
try:
    from PIL import Image
except ImportError:
    pass

class MultimodalProcessor:
    @staticmethod
    def fetch_live_web_context(topic: str) -> list[Document]:
        """
        Live Academic Web Grounding (Perplexity-Style).
        Fetches the latest academic summaries and articles related to the topic from the live web.
        """
        documents = []
        if not DDGS_AVAILABLE or not topic:
            return documents
            
        print(f"Fetching live web context for: {topic}...")
        try:
            query = f"{topic} research latest papers summary"
            
            # Check Cache First
            cached_results = get_cached_search(query)
            if cached_results:
                print("  -> Using cached web results (saving API limits)")
                results = cached_results
            else:
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=3))
                    save_to_cache(query, results)
                
            for i, r in enumerate(results):
                content = f"Title: {r.get('title', '')}\nSummary: {r.get('body', '')}\nURL: {r.get('href', '')}"
                doc = Document(
                    page_content=content,
                    metadata={"source": r.get('href', f"Live Web Search {i}"), "type": "Live Web Context"}
                )
                documents.append(doc)
            print(f"Successfully fetched {len(documents)} live web sources.")
        except Exception as e:
            print(f"Error fetching live web context: {e}")
            
        return documents

    @staticmethod
    def process_files(uploaded_files, topic: str = "") -> tuple[list[Document], str]:
        """
        Multimodal Input Processing
        Extracts text from documents and images (using OCR when possible).
        Automatically executes CodeInterpreter on CSV datasets.
        Converts this into a unified list of LangChain documents and a continuous project data string.
        """
        documents = []
        structured_text_blocks = []
        
        for file_obj in uploaded_files:
            _ext = os.path.splitext(file_obj.name)[1].lower()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=_ext) as tmp:
                tmp.write(file_obj.getvalue())
                tmp_path = tmp.name
                
            try:
                if _ext == '.pdf':
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()
                    
                    if not docs or all(len(d.page_content.strip()) < 10 for d in docs):
                        # PDF might be scanned. Use OCR if available
                        if OCR_AVAILABLE:
                            print(f"Running OCR on scanned PDF: {file_obj.name}")
                            images = convert_from_path(tmp_path)
                            ocr_text = ""
                            for i, img in enumerate(images):
                                text = pytesseract.image_to_string(img)
                                ocr_text += text + "\n"
                            
                            doc = Document(page_content=ocr_text, metadata={"source": file_obj.name, "type": "OCR"})
                            documents.append(doc)
                            structured_text_blocks.append(f"Source: {file_obj.name}\n{ocr_text}")
                        else:
                            print("PDF appears scanned but OCR dependencies missing.")
                            
                    else:
                        for i, doc in enumerate(docs):
                            doc.metadata['source'] = file_obj.name
                            doc.metadata['page'] = doc.metadata.get('page', i)
                        documents.extend(docs)
                        # Build structural block
                        text = " ".join([d.page_content for d in docs])
                        structured_text_blocks.append(f"Source: {file_obj.name}\n{text}")
                        
                elif _ext == '.csv':
                    print(f"Detected CSV Dataset: {file_obj.name}. Launching Code Interpreter...")
                    interpreter = CodeInterpreter()
                    plot_path, analysis_text = interpreter.analyze_csv(tmp_path, topic)
                    
                    csv_block = f"Source Dataset: {file_obj.name}\n"
                    if analysis_text:
                        csv_block += f"Statistical Analysis Summary:\n{analysis_text}\n"
                    if plot_path:
                        # Provide the LLM with the markdown format so it might include it
                        csv_block += f"Generated Visualization (Markdown format to embed): ![Statistical Plot]({plot_path})\n"
                        
                    # Also load the raw text
                    try:
                        loader = TextLoader(tmp_path, encoding='utf-8')
                        docs = loader.load()
                    except Exception:
                        loader = TextLoader(tmp_path, encoding='latin-1')
                        docs = loader.load()
                    
                    # We truncate the raw CSV in documents to avoid context overflow if it's huge, 
                    # relying instead on the Interpreter's summary.
                    for doc in docs:
                        doc.metadata['source'] = file_obj.name
                        # Only keep first 2000 chars of raw CSV for embedding to save space
                        doc.page_content = doc.page_content[:2000] + "... [TRUNCATED]"
                        
                    documents.extend(docs)
                    structured_text_blocks.append(csv_block)

                elif _ext in ['.txt', '.md']:
                    # Try UTF-8 first, fall back to latin-1 for Windows-encoded files
                    try:
                        loader = TextLoader(tmp_path, encoding='utf-8')
                        docs = loader.load()
                    except Exception:
                        loader = TextLoader(tmp_path, encoding='latin-1')
                        docs = loader.load()
                    for i, doc in enumerate(docs):
                        doc.metadata['source'] = file_obj.name
                    documents.extend(docs)
                    text = " ".join([d.page_content for d in docs])
                    structured_text_blocks.append(f"Source: {file_obj.name}\n{text}")

                elif _ext in ['.png', '.jpg', '.jpeg']:
                    print(f"Detected Image: {file_obj.name}. Sending to True Vision Model (VLM)...")
                    # Use True VLM to analyze the image
                    vlm_analysis = analyze_image_with_vlm(tmp_path)
                    
                    if vlm_analysis:
                        doc = Document(page_content=vlm_analysis, metadata={"source": file_obj.name, "type": "VLM Analysis"})
                        documents.append(doc)
                        structured_text_blocks.append(f"Source Image: {file_obj.name}\nVLM Analytical Summary:\n{vlm_analysis}")
                    else:
                        print(f"VLM failed or missing. Falling back to OCR for {file_obj.name}...")
                        if OCR_AVAILABLE:
                            try:
                                img = Image.open(tmp_path)
                                text = pytesseract.image_to_string(img)
                                if text.strip():
                                    doc = Document(page_content=text, metadata={"source": file_obj.name, "type": "Image OCR"})
                                    documents.append(doc)
                                    structured_text_blocks.append(f"Source Image (OCR): {file_obj.name}\n{text}")
                            except Exception as e:
                                print(f"OCR Fallback failed: {e}")
                        else:
                            print(f"Skipping Image {file_obj.name}: VLM and OCR tools both unavailable.")

            finally:
                os.unlink(tmp_path)
                
        project_data = "\n\n---\n\n".join(structured_text_blocks)
        return documents, project_data
