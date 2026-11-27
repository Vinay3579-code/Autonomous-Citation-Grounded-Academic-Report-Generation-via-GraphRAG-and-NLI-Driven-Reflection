# Autonomous Citation-Grounded Academic Report Generator

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](api.py)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

An autonomous research and academic writing platform that turns multimodal source materials (**PDFs, datasets, figures, notes, and web sources**) into structured, thoroughly cited, and fact-checked academic reports.

Unlike standard LLM wrappers that fabricate references, every claim is grounded via **Hybrid GraphRAG** and audited through an automated **NLI-Driven Reflection Loop** before export.

---

## Why Use This Platform

- **Zero Fabricated Citations** — Inline citations (`[1]`, `[2]`, …) are strictly validated against retrieved source excerpts and compiled into a unified, deduplicated bibliography.
- **Automated Fact-Checking & Self-Correction** — Built-in Natural Language Inference (NLI) audits generated claims against source evidence and automatically refines low-confidence sections before finalizing.
- **True Multimodal Research Input** — Ingests PDFs (including scanned documents via OCR), text/markdown notes, CSV datasets (automated statistical EDA & charts), and figures/diagrams via multimodal vision.
- **Publication-Ready Exports** — One-click export to **Microsoft Word (`.docx`)**, **PDF (`.pdf`)**, **LaTeX (`.tex`)**, **Markdown (`.md`)**, and **JSON Audit Reports (`.json`)** with embedded diagrams.
- **Flexible Templates** — Supports University Project Reports (13 sections), IEEE Research Papers, and Technical Literature Surveys with customizable section selection.
- **UI + Developer API** — Ships with both an interactive **Streamlit Studio** and a **FastAPI REST API** with OpenAPI/Swagger documentation.

---

## High-Level Workflow

```mermaid
flowchart LR
    A["Multimodal Inputs<br/>(PDF · CSV · Images · Notes)"] --> B["Hybrid Knowledge Indexing<br/>(Vector + Knowledge Graph)"]
    B --> C["Citation-Grounded<br/>Report Synthesis"]
    C --> D["Automated NLI Audit<br/>& Self-Reflection"]
    D -->|"Refine if needed"| C
    D -->|"Verified"| E["Export<br/>(DOCX · PDF · LaTeX · MD · JSON)"]
```

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/Vinay3579-code/Autonomous-Citation-Grounded-Academic-Report-Generation-via-GraphRAG-and-NLI-Driven-Reflection.git
cd Autonomous-Citation-Grounded-Academic-Report-Generation-via-GraphRAG-and-NLI-Driven-Reflection

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Key
```bash
cp .env.example .env
```
Add your `GEMINI_API_KEY` (or configure an OpenAI-compatible / local model provider) in `.env`.

### 3. Run Locally
```bash
# Interactive Web Studio (http://localhost:8501)
streamlit run app.py

# REST API + Swagger Docs (http://localhost:8000/docs)
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Run with Docker Compose
```bash
docker compose up --build
```

---

## REST API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and active configuration |
| `GET` | `/api/v1/templates` | Available academic report templates |
| `POST` | `/api/v1/reports` | Generate a report with multipart file uploads |
| `POST` | `/api/v1/reports/json` | Generate a report via JSON request |
| `GET` | `/api/v1/reports/{report_id}` | Retrieve report & verification audit |
| `GET` | `/api/v1/reports/{report_id}/export/{fmt}` | Export as `docx`, `pdf`, `tex`, `md`, or `json` |

---

## Verification & Testing

```bash
ruff check src tests app.py api.py
pytest -v
```

---

## Licensing

This repository is dual-licensed:
- **Open Source**: Licensed under the **GNU Affero General Public License v3.0 ([AGPL-3.0](LICENSE))** for personal, academic, and open-source use. Network/SaaS deployments of modified versions must disclose their full source code under AGPL-3.0.
- **Commercial**: For closed-source SaaS hosting, white-labeling, or enterprise integrations without AGPL-3.0 obligations, please contact the author for a commercial license.
