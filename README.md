# Structured Citation-Grounded Academic Report Generation

Welcome to the ultimate academic report generation system. This system is designed around **Hierarchical Planning with Confidence-Aware Reflection**, generating thoroughly cited and rigorously checked academic papers.

## Features

1. **User Input Module**: A beautifully crafted Streamlit application (`app.py`).
2. **Hierarchical Planner Module**: Forces a standard academic outline using Large Language Models (`src/planner.py`).
    - Abstract
    - Introduction
    - Literature Review / Background
    - Methodology
    - Results & Discussion
    - Conclusion & Future Work
    - References
3. **Retrieval Module & Query Generator**: Generates diverse queries per section and fetches from a RAG FAISS index or DuckDuckGo web search (`src/retriever.py`).
4. **Content & Citation Generator**: Synthesizes retrieved evidence into formal academic prose, appending factual inline citations (`src/generator.py`).
5. **Confidence Evaluation Module**: Rigorous quality checks (`src/evaluator.py`). 
    - **Evidence Support Check**
    - **Citation Coverage Check**
    - **Structural Completeness Check**
    - **Consistency (NLI Check)** using MNLI/SciFact datasets (Default model: `microsoft/deberta-base-mnli`).
6. **Reflection Module**: If an output section falls below the 60% confidence baseline, it automatically triggers a query-reformulation and regeneration loop (`src/workflow.py`).

## Dataset Evaluation (For Academic Testing)

This architecture was designed to be rigorously tested on benchmark datasets:
- **Retrieval Evaluation**: `arXiv`, `S20RC`
- **QA/Generation Evaluation**: `SQuAD`, `HotpotQA`
- **NLI & Hallucination Diagnostics**: `MNLI`, `FEVER`, **`SciFact`** (Primary/Most Important).

*To evaluate on SciFact, point the `evaluate_consistency_nli` NLI model in `src/config.py` to `razent/SciFact-RoBERTa-large` or maintain standard `MNLI` checkpoints to observe zero-shot adaptability on scientific claims.*

## How to Run

1. Ensure your `.env` contains your LLM provider key (e.g., `GOOGLE_API_KEY` or `GROQ_API_KEY`). By default, it expects a Gemini key. (You can change `LLM_PROVIDER` in `src/config.py`).
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Run the Streamlit Interface:
```bash
streamlit run app.py
```
