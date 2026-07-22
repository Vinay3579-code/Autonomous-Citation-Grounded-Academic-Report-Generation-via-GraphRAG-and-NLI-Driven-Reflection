# Autonomous Citation-Grounded Academic Report Generation via GraphRAG and NLI-Driven Reflection

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/VectorStore-FAISS-green)
![DeBERTa](https://img.shields.io/badge/NLI-DeBERTa-yellow)
![License](https://img.shields.io/badge/License-MIT-purple)

Welcome to the **EdgeAI-RAG-Agent** repository. This project is a state-of-the-art autonomous AI framework designed to generate deeply structured, thoroughly cited, and factually verified academic reports. 

By intertwining **Hybrid Retrieval-Augmented Generation (GraphRAG + FAISS)** with a strict **Natural Language Inference (NLI) reflection loop**, this system mathematically verifies its own outputs to eliminate AI hallucinations and ensure rigorous academic standards.

---

## 🌟 Key Features

- **Hierarchical Planning:** Automatically sections the report into standard academic chapters (Abstract, Introduction, Literature Review, Methodology, Results, Conclusion).
- **Hybrid Retrieval (GraphRAG + FAISS):** Parses multimodal inputs (PDFs, Images via OCR) and performs deep semantic retrieval and entity linking.
- **Citation-Grounded Generation:** Every generated claim is strictly backed by inline citations `[1]`, linked directly to the retrieved vector chunks.
- **NLI-Driven Reflection Loop:** Evaluates drafts using a DeBERTa MNLI cross-encoder. If the confidence threshold falls below a baseline, the system actively triggers a query-reformulation and regenerates the text.
- **Interactive UI:** A beautiful, streamlined Streamlit application for end-to-end report generation and downloading (DOCX/PDF).

---

## 🏗️ System Architecture

Our architecture is built on a modular pipeline designed for strict factual integrity:

1. **Input Processing Module:** Extracts text via PyMuPDF and Tesseract OCR.
2. **Knowledge Base Construction:** Chunks text and generates dense embeddings (BGE Models).
3. **Retrieval Module:** Uses CrossEncoder-assisted reranking to fetch Top-K contexts.
4. **Content Generator:** Local LLMs draft the content section-by-section.
5. **Confidence Evaluator:** Performs structural, citation, and factual consistency checks using SciFact/MNLI datasets.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Vinay3579-code/Autonomous-Academic-Report-Generator.git
cd Autonomous-Academic-Report-Generator
```

### 2. Create a Virtual Environment
```bash
python -m venv .venv
# On Windows use: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add your preferred LLM provider keys (e.g., Gemini, Groq, or OpenAI):
```env
GOOGLE_API_KEY=your_api_key_here
```
*(Note: You can change the default `LLM_PROVIDER` in `src/config.py`)*

---

## 🚀 Usage

Launch the interactive Streamlit interface:
```bash
streamlit run app.py
```
1. **Upload** your source documents (PDFs, TXT, Images).
2. **Provide** a target research topic.
3. **Generate** the report and watch the NLI Reflection Loop verify facts in real-time.
4. **Export** the final citation-grounded report as a PDF or DOCX file.

---

## 📊 Dataset Evaluation (For Academic Testing)

This architecture is rigorously benchmarked on standard QA and NLI datasets:
- **Retrieval:** `arXiv`, `S20RC`
- **Generation:** `SQuAD`, `HotpotQA`
- **Hallucination Diagnostics:** `MNLI`, `FEVER`, **`SciFact`** (Primary).

*To evaluate on SciFact, point the NLI model in `src/config.py` to `razent/SciFact-RoBERTa-large`.*

---
*Built for rigorous academic documentation and autonomous AI research.*
