# Autonomous Citation-Grounded Academic Report Generation via GraphRAG and NLI-Driven Reflection

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Gemini](https://img.shields.io/badge/LLM%20%26%20Vision-Google%20Gemini-4285F4?logo=google&logoColor=white)](src/llm_factory.py)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](api.py)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

A production-grade autonomous AI research framework that synthesizes structured, citation-grounded, and factually verified academic reports from multimodal sources (**PDFs, TXT/MD, CSV datasets, images, and optional live web search**).

By fusing **Hybrid Retrieval (FAISS + BGE Dense Embeddings + Multi-Hop NetworkX GraphRAG + CrossEncoder Reranking)** with a **Sentence-Level Natural Language Inference (NLI) Reflection Loop**, the system mathematically audits every generated section for factual consistency and automatically reformulates queries to eliminate hallucinations.

---

## System Architecture

```mermaid
flowchart TD
    A["User Input (Topic + PDF / TXT / CSV / Images)"] --> B["Multimodal Processor<br/>(pypdf + OCR · Safe CSV EDA · Gemini Vision)"]
    B --> C["Hybrid Knowledge Base<br/>(FAISS BGE Vectors + NetworkX GraphRAG)"]
    A --> D["Hierarchical Planner<br/>(13-Sec Project / IEEE Paper / Tech Survey)"]
    D --> E["Targeted Query Generator"]
    E --> F["Hybrid Retriever + CrossEncoder Reranker"]
    C --> F
    F --> G["Citation-Grounded Generator<br/>(Google Gemini SDK / OpenAI-Compat / Local HF)"]
    G --> H["Sentence-Level NLI Evaluator<br/>(DeBERTa-MNLI / SciFact 4-Pillar Audit)"]
    H -->|"Confidence < Threshold"| I["Reflection Loop<br/>(Query Reformulation & Retry)"]
    I --> F
    H -->|"Confidence >= Threshold"| J["Single-Pass Global Citation Aggregator<br/>+ Dynamic Matplotlib Diagrams"]
    J --> K["Exports: DOCX · PDF · LaTeX · Markdown · JSON Audit<br/>(Streamlit UI & FastAPI REST API)"]
```

---

## Key Capabilities

| Capability | Implementation Details |
| :--- | :--- |
| **Multimodal Ingestion** | Extracts PDFs (`pypdf` + Tesseract OCR fallback for scanned docs), text/markdown, CSV datasets (safe deterministic `pandas`/`matplotlib` EDA + correlation plots), and images via **Google Gemini Vision** (with OCR fallback). |
| **Hybrid GraphRAG + FAISS** | Chunks documents into a lazy-loaded **FAISS** index (`BAAI/bge-small-en-v1.5`) alongside an LLM-extracted **NetworkX** directed Knowledge Graph with bounded multi-hop BFS traversal and `ms-marco-MiniLM-L-6-v2` CrossEncoder reranking. |
| **Multi-Template Planning** | Supports **University Project Report (13 sections)**, **IEEE Research Paper (7 sections)**, and **Technical Literature Survey (6 sections)** with per-chapter selection. |
| **Sentence-Level NLI Reflection** | Evaluates factual claims individually against cited chunks using dynamic `id2label` resolution (`microsoft/deberta-base-mnli` or `razent/SciFact-RoBERTa-large`). Sections scoring below the threshold trigger query reformulation and regeneration. |
| **Collision-Free Citations** | Single-pass regex remapping normalizes per-section markers (`[1], [2]`) into a deduplicated global bibliography without marker-overwrite collisions. |
| **Multi-Format Export** | Exports publication-ready **Word (`.docx`)**, **PDF (`.pdf`)**, **LaTeX (`.tex`)**, **Markdown (`.md`)**, and **JSON NLI Audit Bundles (`.json`)** with embedded diagrams. |
| **Dual Interface** | Interactive **Streamlit** studio (live sidebar controls, NLI audit scorecard, Knowledge Graph explorer, persistent history) + **FastAPI** REST API with Swagger UI (`/docs`). |

---

## Mathematical Confidence Formulation

Every section and subsection is scored on a `[0, 1]` scale via four weighted pillars ([`src/evaluator.py`](src/evaluator.py)):

$$\text{Confidence} = 0.50 \cdot S_{\text{NLI}} + 0.20 \cdot S_{\text{Evidence}} + 0.10 \cdot S_{\text{Coverage}} + 0.20 \cdot S_{\text{Structure}}$$

- **$S_{\text{NLI}}$ (Sentence-Level Consistency)**: Mean claim faithfulness across extracted sentences verified against their specifically cited chunks (`[k]`), penalizing contradictions.
- **$S_{\text{Evidence}}$ (Evidence Support)**: Fraction of factual sentences backed by inline citations.
- **$S_{\text{Coverage}}$ (Citation Coverage)**: Diversity of distinct retrieved sources utilized.
- **$S_{\text{Structure}}$ (Structural Completeness)**: Ensures substantive academic depth and formatting.

---

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Vinay3579-code/Autonomous-Citation-Grounded-Academic-Report-Generation-via-GraphRAG-and-NLI-Driven-Reflection.git
cd Autonomous-Citation-Grounded-Academic-Report-Generation-via-GraphRAG-and-NLI-Driven-Reflection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` and add your **Google Gemini API key** (get one at [Google AI Studio](https://aistudio.google.com/)):
```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Optional: switch `LLM_PROVIDER=openai_compatible` for Groq/OpenAI/Ollama, or `LLM_PROVIDER=local_hf` for local GPU models like Qwen2.5.)*

### 3. Launch the Streamlit Studio
```bash
streamlit run app.py
```
Open **http://localhost:8501**.

### 4. Launch the FastAPI REST Backend
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI / Swagger docs: **http://localhost:8000/docs**.

### 5. Run with Docker Compose (UI + API)
```bash
docker compose up --build
```
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI Docs**: `http://localhost:8000/docs`

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, active provider/model, and saved report count |
| `GET` | `/api/v1/templates` | List available academic templates and section structures |
| `POST` | `/api/v1/reports` | Generate a report via `multipart/form-data` with file uploads |
| `POST` | `/api/v1/reports/json` | Generate a report via JSON payload with inline text sources |
| `GET` | `/api/v1/reports` | List all persisted historical reports |
| `GET` | `/api/v1/reports/{report_id}` | Retrieve full `ReportBundle` JSON with NLI verification audit |
| `GET` | `/api/v1/reports/{report_id}/export/{fmt}` | Download report as `docx`, `pdf`, `tex`, `md`, or `json` |
| `DELETE` | `/api/v1/reports/{report_id}` | Delete a persisted report and its diagrams |

---

## Project Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions: Ruff lint + Pytest matrix
├── src/
│   ├── config.py              # Pydantic settings + structured logging
│   ├── schemas.py             # Typed models (ReportBundle, Citation, SectionEvaluation, GraphStats)
│   ├── llm_factory.py         # Unified Google Gemini (google-genai), OpenAI-compat & Local HF client
│   ├── input_processor.py     # Multimodal ingestion (PDF/OCR, TXT/MD, CSV, Gemini Vision) + cached web
│   ├── graph_builder.py       # NetworkX GraphRAG triplet extractor & multi-hop BFS retriever
│   ├── retriever.py           # Lazy BGE + FAISS + GraphRAG fusion + CrossEncoder reranker
│   ├── planner.py             # Multi-template hierarchical academic planner
│   ├── generator.py           # Citation-grounded generator with marker hygiene & degeneration guard
│   ├── evaluator.py           # Sentence-level NLI verifier with dynamic id2label resolution
│   ├── code_interpreter.py    # Safe deterministic CSV EDA + optional AST-checked Docker sandbox
│   ├── diagram_generator.py   # Dynamic topic-tailored Matplotlib academic diagrams
│   ├── exporters.py           # DOCX, pure-Python PDF, LaTeX, Markdown & JSON exporters
│   ├── storage.py             # Persistent per-report storage (history/<report_id>/)
│   ├── workflow.py            # End-to-end pipeline with single-pass citation remapping & reflection
│   ├── train_nli.py           # SciFact DeBERTa fine-tuning script
│   └── dataset_trainer.py     # Academic benchmark dataset integration suite
├── tests/                     # Comprehensive offline unit & FastAPI integration test suite
├── app.py                     # Production Streamlit studio
├── api.py                     # Production FastAPI REST backend
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Dual UI + API deployment
├── pyproject.toml             # Packaging, pytest & ruff config
├── requirements.txt           # Dependencies
└── .env.example               # Configuration template
```

---

## Testing & Quality Checks

The test suite mocks LLM and neural NLI weights so CI runs deterministically and offline in seconds:

```bash
ruff check src tests app.py api.py
pytest -v
```

---

## Academic Benchmarks & NLI Fine-Tuning

Designed for rigorous evaluation across standard scientific QA and verification corpora:
- **Retrieval**: `arXiv`, `S2ORC`
- **QA / Synthesis**: `SQuAD v2.0`, `HotpotQA`
- **Hallucination / NLI Diagnostics**: `MNLI`, `FEVER`, **`SciFact`**

Fine-tune the NLI verifier on SciFact:
```bash
python src/train_nli.py
```
Then set `NLI_MODEL=./models/scifact_nli_model` (or `razent/SciFact-RoBERTa-large`) in `.env`.

---

## License

Released under the [MIT License](LICENSE).
