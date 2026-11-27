"""Tests for multi-format exporters (DOCX, PDF, LaTeX, MD, JSON) and safe CSV CodeInterpreter."""

from pathlib import Path

from src.code_interpreter import CodeInterpreter, validate_python_ast
from src.diagram_generator import DiagramGenerator
from src.exporters import export_report
from src.schemas import (
    Citation,
    GraphStats,
    ReportBundle,
    ReportMetadata,
    SectionEvaluation,
    SectionResult,
)


def _sample_bundle(tmp_path: Path, fake_llm) -> ReportBundle:
    diag = DiagramGenerator("GraphRAG Report", output_dir=tmp_path / "diags", llm=fake_llm)
    arch_png = diag.generate_system_architecture()

    return ReportBundle(
        metadata=ReportMetadata(
            report_id="report_test_001",
            topic="Autonomous GraphRAG Academic Report",
            template="ieee_paper",
            model_used="mock-gemini",
            provider_used="mock",
            generation_time_seconds=1.25,
            total_chunks_indexed=10,
            total_unique_sources=1,
            average_confidence=0.88,
            reflection_count=0,
            graph_stats=GraphStats(nodes=4, edges=3, sample_triplets=[("GraphRAG", "uses", "FAISS")]),
        ),
        markdown=(
            "# Autonomous GraphRAG Academic Report\n\n"
            "## 1. System Architecture & Design\n\n"
            "The system combines **FAISS** and *GraphRAG* for grounded synthesis [1].\n\n"
            "| Metric | Value |\n"
            "| --- | --- |\n"
            "| Faithfulness | 0.91 |\n\n"
            "## References\n\n"
            "**[1]** Paper A — *paper_a.pdf*\n"
        ),
        sections=[
            SectionResult(
                section_id=1,
                title="System Architecture & Design",
                content="The system combines **FAISS** and *GraphRAG* for grounded synthesis [1].",
                citations=[Citation(number=1, marker="[1]", source="paper_a.pdf", title="Paper A")],
                evaluation=SectionEvaluation(
                    consistency_nli=0.9,
                    evidence_support=1.0,
                    citation_coverage=0.5,
                    structural_completeness=1.0,
                    overall_confidence=0.9,
                ),
            )
        ],
        references=[Citation(number=1, marker="[1]", source="paper_a.pdf", title="Paper A")],
        diagrams={"System Architecture & Design": [arch_png]},
    )


def test_all_five_export_formats(tmp_path: Path, fake_llm) -> None:
    bundle = _sample_bundle(tmp_path, fake_llm)

    docx_bytes, docx_mime, docx_ext = export_report(bundle, "docx")
    assert docx_ext == "docx"
    assert "wordprocessingml" in docx_mime
    assert docx_bytes[:2] == b"PK"  # Valid OOXML zip archive

    pdf_bytes, pdf_mime, pdf_ext = export_report(bundle, "pdf")
    assert pdf_ext == "pdf"
    assert pdf_mime == "application/pdf"
    assert pdf_bytes.startswith(b"%PDF")

    tex_bytes, _, tex_ext = export_report(bundle, "tex")
    assert tex_ext == "tex"
    assert b"\\documentclass" in tex_bytes
    assert b"\\begin{thebibliography}" in tex_bytes

    md_bytes, _, md_ext = export_report(bundle, "md")
    assert md_ext == "md"
    assert b"Autonomous GraphRAG Academic Report" in md_bytes

    json_bytes, _, json_ext = export_report(bundle, "json")
    assert json_ext == "json"
    assert b"report_test_001" in json_bytes


def test_code_interpreter_ast_security_and_deterministic_eda(tmp_path: Path) -> None:
    ok, _ = validate_python_ast("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})")
    assert ok is True

    bad_import, reason = validate_python_ast("import os\nos.system('whoami')")
    assert bad_import is False
    assert "os" in reason

    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("year,temp_anomaly,yield_index\n2020,0.8,95.2\n2021,1.0,91.5\n2022,1.2,88.0\n", encoding="utf-8")

    interpreter = CodeInterpreter(output_dir=tmp_path / "eda")
    plot_path, summary = interpreter.analyze_csv(csv_file, topic="Climate Yields")
    assert plot_path is not None
    assert Path(plot_path).exists()
    assert "Dataset Shape: 3 rows x 3 columns" in summary
    assert "Pearson r" in summary
