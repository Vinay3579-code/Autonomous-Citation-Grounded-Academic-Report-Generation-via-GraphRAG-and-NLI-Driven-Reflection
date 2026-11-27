"""Multi-format Academic Report Exporters: DOCX, PDF (pure Python), LaTeX, Markdown, and JSON."""

from __future__ import annotations

import io
import os
import re

from src.config import get_logger
from src.schemas import ReportBundle

logger = get_logger(__name__)


def _add_markdown_runs(paragraph, text: str) -> None:
    """Render inline **bold**, *italic*, and `code` spans into python-docx runs."""
    parts = re.split(r"(\*\*.*?\*\*|\*[^*]+\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*"):
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Courier New"
        else:
            paragraph.add_run(part)


def export_docx(bundle: ReportBundle) -> bytes:
    """Export a ReportBundle to a formatted Microsoft Word (.docx) document."""
    try:
        from docx import Document as DocxDocument
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt
    except ImportError as exc:
        raise RuntimeError("python-docx is required for DOCX export. Run: pip install python-docx") from exc

    doc = DocxDocument()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    # Metadata header line
    meta = bundle.metadata
    meta_para = doc.add_paragraph()
    meta_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_run = meta_para.add_run(
        f"Template: {meta.template} | Model: {meta.model_used} | "
        f"Avg NLI Confidence: {meta.average_confidence:.2f} | Sources: {meta.total_unique_sources}"
    )
    meta_run.italic = True
    meta_run.font.size = Pt(9.5)

    lines = bundle.markdown.split("\n")
    in_table = False
    table_lines: list[str] = []

    def _flush_table() -> None:
        if not table_lines:
            return
        rows = []
        for raw in table_lines:
            if re.match(r"^\|?[\s\-:|]+\|?$", raw.strip()):
                continue
            cells = [c.strip() for c in raw.strip().strip("|").split("|")]
            rows.append(cells)
        if rows:
            num_cols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=num_cols)
            table.style = "Table Grid"
            for r_idx, row_data in enumerate(rows):
                for c_idx, cell_text in enumerate(row_data):
                    if c_idx < num_cols:
                        cell = table.cell(r_idx, c_idx)
                        cell.text = ""
                        p = cell.paragraphs[0]
                        _add_markdown_runs(p, cell_text)
                        if r_idx == 0:
                            for run in p.runs:
                                run.bold = True
        table_lines.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_table:
                _flush_table()
                in_table = False
            continue

        if stripped.startswith("|"):
            in_table = True
            table_lines.append(stripped)
            continue
        if in_table:
            _flush_table()
            in_table = False

        if stripped.startswith("# ") and not stripped.startswith("## "):
            heading = doc.add_heading(stripped[2:].strip(), level=0)
            heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith("## "):
            heading_text = stripped[3:].strip()
            doc.add_heading(heading_text, level=1)
            sec_key = re.sub(r"^\d+\.\s*", "", heading_text)
            for diag_path in bundle.diagrams.get(sec_key, []):
                if os.path.exists(diag_path):
                    doc.add_picture(diag_path, width=Inches(5.8))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            _add_markdown_runs(p, stripped[2:].strip())
        else:
            p = doc.add_paragraph()
            _add_markdown_runs(p, stripped)

    if in_table:
        _flush_table()

    # Append NLI Quality Audit Appendix
    if bundle.sections:
        doc.add_heading("Appendix: NLI Verification Audit", level=1)
        audit_table = doc.add_table(rows=len(bundle.sections) + 1, cols=6)
        audit_table.style = "Table Grid"
        headers = ["Section", "NLI Consistency", "Evidence Support", "Citations", "Attempts", "Overall"]
        for idx, h in enumerate(headers):
            cell = audit_table.cell(0, idx)
            cell.text = h
            for run in cell.paragraphs[0].runs:
                run.bold = True
        for row_idx, sec in enumerate(bundle.sections, start=1):
            ev = sec.evaluation
            vals = [
                sec.title,
                f"{ev.consistency_nli:.2f}" if ev else "N/A",
                f"{ev.evidence_support:.2f}" if ev else "N/A",
                str(len(sec.citations)),
                str(ev.attempts) if ev else "1",
                f"{ev.overall_confidence:.2f}" if ev else "N/A",
            ]
            for c_idx, val in enumerate(vals):
                audit_table.cell(row_idx, c_idx).text = val

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _pdf_safe_text(text: str) -> str:
    """Normalize unicode punctuation to latin-1 safe glyphs for built-in PDF Helvetica font."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_pdf(bundle: ReportBundle) -> bytes:
    """Export a ReportBundle to a clean PDF document using pure-Python fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise RuntimeError("fpdf2 is required for PDF export. Run: pip install fpdf2") from exc

    class AcademicPDF(FPDF):
        def header(self) -> None:
            if self.page_no() > 1:
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(110, 110, 110)
                self.cell(0, 6, _pdf_safe_text(bundle.metadata.topic[:85]), align="R", new_x="LMARGIN", new_y="NEXT")
                self.ln(2)

        def footer(self) -> None:
            self.set_y(-14)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 8, f"Page {self.page_no()}", align="C")

    pdf = AcademicPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 18, 18)
    pdf.add_page()

    # Title Banner
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20, 35, 80)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 9, _pdf_safe_text(bundle.metadata.topic), align="C")
    pdf.ln(2)

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    meta_line = (
        f"Avg Confidence: {bundle.metadata.average_confidence:.2f}  |  "
        f"Unique Sources: {bundle.metadata.total_unique_sources}  |  "
        f"Graph Nodes/Edges: {bundle.metadata.graph_stats.nodes}/{bundle.metadata.graph_stats.edges}"
    )
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, 6, _pdf_safe_text(meta_line), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    for line in bundle.markdown.split("\n"):
        stripped = line.strip()
        if not stripped:
            pdf.ln(2)
            continue
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue  # Already rendered as cover title
        pdf.set_x(pdf.l_margin)
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            pdf.ln(3)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(20, 35, 80)
            pdf.multi_cell(pdf.epw, 7, _pdf_safe_text(heading))
            pdf.ln(1)

            sec_key = re.sub(r"^\d+\.\s*", "", heading)
            for diag_path in bundle.diagrams.get(sec_key, []):
                if os.path.exists(diag_path):
                    if pdf.get_y() > 200:
                        pdf.add_page()
                    pdf.set_x(pdf.l_margin)
                    pdf.image(diag_path, w=min(165, pdf.epw))
                    pdf.ln(3)
        elif stripped.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(40, 55, 95)
            pdf.multi_cell(pdf.epw, 6, _pdf_safe_text(stripped[4:].strip()))
            pdf.ln(1)
        elif stripped.startswith("|"):
            if re.match(r"^\|?[\s\-:|]+\|?$", stripped):
                continue
            pdf.set_font("Courier", "", 8.5)
            pdf.set_text_color(30, 30, 30)
            pdf.multi_cell(pdf.epw, 5, _pdf_safe_text(stripped))
        elif stripped.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_text_color(25, 25, 25)
            pdf.multi_cell(pdf.epw, 5.5, _pdf_safe_text("  * " + stripped[2:].strip()))
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_text_color(25, 25, 25)
            pdf.multi_cell(pdf.epw, 5.5, _pdf_safe_text(stripped))

    raw = pdf.output()
    return bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("latin-1")


def _escape_latex(text: str) -> str:
    specials = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = "".join(specials.get(ch, ch) for ch in text)
    out = re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", out)
    out = re.sub(r"\*(.*?)\*", r"\\textit{\1}", out)
    return out


def export_latex(bundle: ReportBundle) -> str:
    """Export a ReportBundle to a compilable LaTeX (.tex) source document."""
    title = _escape_latex(bundle.metadata.topic)
    lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{hyperref}",
        r"\usepackage{graphicx}",
        r"\title{" + title + "}",
        r"\author{Generated via GraphRAG + NLI-Driven Reflection}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\newpage",
        "",
    ]

    for sec in bundle.sections:
        lines.append(r"\section{" + _escape_latex(sec.title) + "}")
        for raw in sec.content.split("\n"):
            stripped = raw.strip()
            if not stripped:
                lines.append("")
                continue
            if stripped.startswith("### "):
                lines.append(r"\subsection{" + _escape_latex(stripped[4:].strip()) + "}")
            elif stripped.startswith(("- ", "* ")):
                lines.append(r"\noindent $\bullet$ " + _escape_latex(stripped[2:].strip()) + r" \\")
            else:
                lines.append(_escape_latex(stripped))
        lines.append("")

    if bundle.references:
        lines.append(r"\begin{thebibliography}{99}")
        for ref in bundle.references:
            label = f"ref{ref.number}"
            display = _escape_latex(ref.title or ref.source)
            src = _escape_latex(ref.source)
            lines.append(f"\\bibitem{{{label}}} {display}. \\textit{{{src}}}.")
        lines.append(r"\end{thebibliography}")

    lines.append(r"\end{document}")
    return "\n".join(lines)


def export_markdown(bundle: ReportBundle) -> str:
    """Return the complete Markdown report."""
    return bundle.markdown


def export_json(bundle: ReportBundle) -> str:
    """Return the complete structured ReportBundle including NLI audit logs as JSON."""
    return bundle.model_dump_json(indent=2)


def export_report(bundle: ReportBundle, fmt: str) -> tuple[bytes, str, str]:
    """Dispatch export by format name -> returns ``(payload_bytes, mime_type, file_extension)``."""
    fmt_clean = fmt.strip().lower()
    if fmt_clean == "docx":
        return (
            export_docx(bundle),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        )
    if fmt_clean == "pdf":
        return export_pdf(bundle), "application/pdf", "pdf"
    if fmt_clean in {"tex", "latex"}:
        return export_latex(bundle).encode("utf-8"), "application/x-tex", "tex"
    if fmt_clean in {"md", "markdown"}:
        return export_markdown(bundle).encode("utf-8"), "text/markdown", "md"
    if fmt_clean == "json":
        return export_json(bundle).encode("utf-8"), "application/json", "json"
    raise ValueError(f"Unsupported export format: {fmt}")
