"""End-to-end Autonomous Citation-Grounded Academic Report Workflow.

Orchestrates:
1. Multimodal ingestion (PDF/OCR, TXT/MD, CSV EDA, Image Vision/OCR) + optional web grounding
2. Hybrid Knowledge Base construction (FAISS + BGE embeddings + NetworkX GraphRAG)
3. Multi-template hierarchical planning
4. Section & subsection synthesis with sentence-level NLI evaluation & reflection loop
5. Dynamic academic diagram generation saved persistently
6. Single-pass global citation remapping (eliminating sequential replacement collisions)
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config import config, get_logger
from src.diagram_generator import DiagramGenerator
from src.evaluator import Evaluator
from src.evaluator import evaluator as default_evaluator
from src.generator import generate_section_content
from src.input_processor import MultimodalProcessor
from src.llm_factory import BaseLLMClient, get_llm
from src.planner import generate_plan
from src.retriever import generate_queries, initialize_kb, reformulate_queries, retrieve
from src.schemas import (
    Citation,
    GraphStats,
    ReportBundle,
    ReportMetadata,
    RunConfig,
    SectionEvaluation,
    SectionResult,
)
from src.storage import ReportStorage

logger = get_logger(__name__)


def remap_citations_single_pass(
    content: str,
    section_citations: list[Citation],
    global_source_to_num: dict[str, int],
    global_ref_list: list[Citation],
) -> tuple[str, list[Citation]]:
    """Remap local markers ([1], [2], ...) to global reference indices in ONE regex pass.

    A naive sequential ``content.replace(local, global)`` loop corrupts citations
    whenever a remapped target marker (e.g., [1] -> [2]) collides with another
    local marker ([2] -> [5]) processed later in the loop. Single-pass ``re.sub``
    makes collisions impossible.
    """
    local_to_global: dict[str, int] = {}
    remapped_section_citations: list[Citation] = []

    for cite in section_citations:
        source = cite.source.strip()
        if not source:
            continue
        if source not in global_source_to_num:
            new_num = len(global_ref_list) + 1
            global_source_to_num[source] = new_num
            global_ref_list.append(
                Citation(
                    number=new_num,
                    marker=f"[{new_num}]",
                    source=source,
                    title=cite.title or source,
                    snippet=cite.snippet,
                    source_type=cite.source_type,
                )
            )
        global_num = global_source_to_num[source]
        if cite.marker:
            local_to_global[cite.marker] = global_num
        remapped_section_citations.append(
            Citation(
                number=global_num,
                marker=f"[{global_num}]",
                source=source,
                title=cite.title or source,
                snippet=cite.snippet,
                source_type=cite.source_type,
            )
        )

    if not local_to_global:
        return content, remapped_section_citations

    def _replace_match(match: re.Match[str]) -> str:
        token = match.group(0)
        mapped = local_to_global.get(token)
        return f"[{mapped}]" if mapped is not None else token

    remapped_content = re.sub(r"\[\d+\]", _replace_match, content)
    return remapped_content, remapped_section_citations


def _merge_evaluations(evals: list[SectionEvaluation]) -> SectionEvaluation:
    """Aggregate multiple subsection evaluations into a single section-level audit."""
    if not evals:
        return SectionEvaluation(
            consistency_nli=1.0,
            evidence_support=1.0,
            citation_coverage=1.0,
            structural_completeness=1.0,
            overall_confidence=1.0,
            attempts=1,
            reflection_triggered=False,
        )
    count = len(evals)
    claims = [c for ev in evals for c in ev.verified_claims][:20]
    return SectionEvaluation(
        consistency_nli=round(sum(e.consistency_nli for e in evals) / count, 4),
        evidence_support=round(sum(e.evidence_support for e in evals) / count, 4),
        citation_coverage=round(sum(e.citation_coverage for e in evals) / count, 4),
        structural_completeness=round(sum(e.structural_completeness for e in evals) / count, 4),
        overall_confidence=round(sum(e.overall_confidence for e in evals) / count, 4),
        attempts=sum(e.attempts for e in evals),
        reflection_triggered=any(e.reflection_triggered for e in evals),
        verified_claims=claims,
        verification_mode=evals[0].verification_mode,
    )


class ReportWorkflow:
    """End-to-end GraphRAG + NLI-Reflection report generation orchestrator."""

    def __init__(
        self,
        topic: str,
        uploaded_files: list[Any] | None = None,
        *,
        run_config: RunConfig | None = None,
        status_callback: Callable[[str], None] | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        llm: BaseLLMClient | None = None,
        evaluator_instance: Evaluator | None = None,
        storage: ReportStorage | None = None,
        use_dense_embeddings: bool = True,
        use_cross_encoder: bool = True,
    ) -> None:
        self.topic = topic.strip()
        self.uploaded_files = uploaded_files or []
        self.run_config = run_config or RunConfig()
        self.status_callback = status_callback
        self.progress_callback = progress_callback
        self.storage = storage or ReportStorage()
        self.evaluator = evaluator_instance or default_evaluator
        self.use_dense_embeddings = use_dense_embeddings
        self.use_cross_encoder = use_cross_encoder

        self.llm = llm or get_llm(
            provider=self.run_config.llm_provider,
            model_name=self.run_config.llm_model,
            api_key=self.run_config.api_key,
        )

        self.enable_web_search = (
            config.enable_web_search
            if self.run_config.enable_web_search is None
            else self.run_config.enable_web_search
        )
        self.confidence_threshold = (
            config.confidence_threshold
            if self.run_config.confidence_threshold is None
            else self.run_config.confidence_threshold
        )
        self.max_retries = (
            config.max_reflection_retries
            if self.run_config.max_retries is None
            else self.run_config.max_retries
        )

        self.report_id = f"report_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
        self.vectorstore: Any = None
        self.graph_kb: Any = None
        self.plan: dict[str, Any] = {}

    def _log(self, msg: str) -> None:
        logger.info(msg)
        if self.status_callback:
            self.status_callback(msg)

    def _progress(self, fraction: float, label: str) -> None:
        if self.progress_callback:
            self.progress_callback(max(0.0, min(1.0, fraction)), label)

    def _generate_with_reflection(
        self,
        section_title: str,
        section_desc: str,
        project_data: str,
        *,
        use_retrieval: bool,
        format_hint: str = "paragraph",
    ) -> tuple[str, list[Citation], SectionEvaluation]:
        """Generate a section or subsection with sentence-level NLI audit and reflection retries."""
        if not use_retrieval:
            content, citations = generate_section_content(
                self.topic,
                section_title,
                section_desc,
                [],
                project_data,
                format_hint=format_hint,
                llm=self.llm,
            )
            evaluation = self.evaluator.evaluate_detailed(
                content, [], citations, attempts=1, reflection_triggered=False
            )
            self._log(
                f"  -> {section_title} | Project-grounded confidence: {evaluation.overall_confidence:.2f}"
            )
            return content, citations, evaluation

        queries = generate_queries(section_title, section_desc, topic=self.topic)
        best_content = ""
        best_citations: list[Citation] = []
        best_eval: SectionEvaluation | None = None
        reflection_triggered = False

        for attempt in range(1, self.max_retries + 1):
            context_docs = retrieve(
                queries,
                vectorstore=self.vectorstore,
                graph_kb=self.graph_kb,
                enable_web_search=self.enable_web_search,
                use_cross_encoder=self.use_cross_encoder,
            )
            content, citations = generate_section_content(
                self.topic,
                section_title,
                section_desc,
                context_docs,
                project_data,
                format_hint=format_hint,
                llm=self.llm,
            )
            evaluation = self.evaluator.evaluate_detailed(
                content,
                context_docs,
                citations,
                attempts=attempt,
                reflection_triggered=reflection_triggered,
            )

            if best_eval is None or evaluation.overall_confidence >= best_eval.overall_confidence:
                best_content = content
                best_citations = citations
                best_eval = evaluation

            self._log(
                f"  -> {section_title} [Attempt {attempt}/{self.max_retries}] "
                f"NLI={evaluation.consistency_nli:.2f} | Overall={evaluation.overall_confidence:.2f}"
            )

            if evaluation.overall_confidence >= self.confidence_threshold:
                break

            if attempt < self.max_retries:
                reflection_triggered = True
                self._log(
                    f"     Confidence {evaluation.overall_confidence:.2f} < {self.confidence_threshold:.2f}; "
                    "triggering NLI Reflection Loop & query reformulation..."
                )
                queries = reformulate_queries(queries, self.topic, section_title, llm=self.llm)

        assert best_eval is not None
        best_eval.reflection_triggered = reflection_triggered
        return best_content, best_citations, best_eval

    def run(self, *, persist: bool = True) -> ReportBundle:
        """Execute the full autonomous report pipeline and return a typed ReportBundle."""
        start_time = time.perf_counter()
        diagrams_dir = self.storage.diagrams_dir(self.report_id)

        self._progress(0.05, "Processing multimodal inputs...")
        self._log(f"Starting report generation [{self.report_id}] for topic: '{self.topic}'")

        documents, project_data, csv_plots = MultimodalProcessor.process_files(
            self.uploaded_files,
            self.topic,
            llm=self.llm,
            artifact_dir=diagrams_dir,
        )

        if self.enable_web_search:
            self._log("Fetching live academic web grounding...")
            web_docs = MultimodalProcessor.fetch_live_web_context(self.topic, enabled=True)
            documents.extend(web_docs)
            self._log(f"Added {len(web_docs)} live web sources.")

        self._progress(0.15, "Building FAISS + GraphRAG Knowledge Base...")
        vs, gkb, chunk_count = initialize_kb(
            documents,
            llm=self.llm,
            use_dense_embeddings=self.use_dense_embeddings,
        )
        self.vectorstore = vs
        self.graph_kb = gkb
        graph_stats = gkb.get_stats() if gkb is not None else GraphStats()
        self._log(
            f"Indexed {chunk_count} chunks | GraphRAG: {graph_stats.nodes} nodes, {graph_stats.edges} edges."
        )

        self._progress(0.22, "Planning academic structure...")
        self.plan = generate_plan(
            self.topic,
            template=self.run_config.template,
            selected_sections=self.run_config.selected_sections,
        )
        sections_plan = self.plan["sections"]
        research_sections: set[str] = self.plan["research_sections"]
        self._log(
            f"Plan ready ({self.plan['template']}): {len(sections_plan)} sections."
        )

        # Process each section & subsection
        raw_sections: list[SectionResult] = []
        total_sections = max(len(sections_plan), 1)
        reflection_count = 0

        for idx, section in enumerate(sections_plan):
            sec_id = int(section["section_id"])
            sec_title = str(section["title"])
            sec_desc = str(section["description"])
            subsections = section.get("subsections", [])
            needs_retrieval = sec_title in research_sections

            frac = 0.25 + 0.55 * (idx / total_sections)
            self._progress(frac, f"Writing section {sec_id}/{total_sections}: {sec_title}")
            self._log(f"--- Section {sec_id}: {sec_title} ---")

            if subsections:
                combined_parts: list[str] = []
                combined_citations: list[Citation] = []
                sub_evals: list[SectionEvaluation] = []
                sub_source_map: dict[str, int] = {}
                sub_local_refs: list[Citation] = []

                for sub in subsections:
                    sub_title = str(sub["title"])
                    sub_desc = str(sub["description"])
                    sub_content, sub_cites, sub_eval = self._generate_with_reflection(
                        f"{sec_title} - {sub_title}",
                        sub_desc,
                        project_data,
                        use_retrieval=needs_retrieval,
                        format_hint=sub.get("format", "paragraph"),
                    )
                    # Normalize local markers across sibling subsections before combining
                    remapped_sub, remapped_cites = remap_citations_single_pass(
                        sub_content, sub_cites, sub_source_map, sub_local_refs
                    )
                    combined_parts.append(f"### {sub_title}\n\n{remapped_sub}")
                    combined_citations.extend(remapped_cites)
                    sub_evals.append(sub_eval)
                    if sub_eval.reflection_triggered:
                        reflection_count += 1

                sec_eval = _merge_evaluations(sub_evals)
                raw_sections.append(
                    SectionResult(
                        section_id=sec_id,
                        title=sec_title,
                        content="\n\n".join(combined_parts),
                        citations=sub_local_refs,
                        evaluation=sec_eval,
                    )
                )
            else:
                content, cites, sec_eval = self._generate_with_reflection(
                    sec_title,
                    sec_desc,
                    project_data,
                    use_retrieval=needs_retrieval,
                    format_hint=section.get("format", "paragraph"),
                )
                if sec_eval.reflection_triggered:
                    reflection_count += 1
                raw_sections.append(
                    SectionResult(
                        section_id=sec_id,
                        title=sec_title,
                        content=content,
                        citations=cites,
                        evaluation=sec_eval,
                    )
                )

        # Generate persistent academic diagrams
        self._progress(0.85, "Generating academic diagrams...")
        diagram_map: dict[str, list[str]] = {}
        if self.run_config.generate_diagrams:
            try:
                diag_gen = DiagramGenerator(self.topic, output_dir=diagrams_dir, llm=self.llm)
                diagram_map = diag_gen.generate_all(
                    section_titles=[s.title for s in raw_sections]
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Diagram generation skipped (non-fatal): %s", exc)

        if csv_plots:
            target_sec = (
                "Results & Discussion"
                if any(s.title == "Results & Discussion" for s in raw_sections)
                else raw_sections[-1].title
            )
            diagram_map.setdefault(target_sec, []).extend(csv_plots)

        # Single-pass global citation remapping & final Markdown assembly
        self._progress(0.93, "Aggregating final report & global references...")
        global_source_to_num: dict[str, int] = {}
        global_refs: list[Citation] = []
        final_sections: list[SectionResult] = []

        for sec in raw_sections:
            remapped_text, remapped_cites = remap_citations_single_pass(
                sec.content,
                sec.citations,
                global_source_to_num,
                global_refs,
            )
            final_sections.append(
                sec.model_copy(update={"content": remapped_text, "citations": remapped_cites})
            )

        markdown = self._assemble_markdown(final_sections, diagram_map, global_refs)

        eval_scores = [
            s.evaluation.overall_confidence for s in final_sections if s.evaluation is not None
        ]
        avg_conf = round(sum(eval_scores) / len(eval_scores), 4) if eval_scores else 1.0
        elapsed = round(time.perf_counter() - start_time, 2)

        metadata = ReportMetadata(
            report_id=self.report_id,
            topic=self.topic,
            template=self.plan["template"],
            model_used=getattr(self.llm, "model_name", "unknown"),
            provider_used=getattr(self.llm, "provider_name", "unknown"),
            generation_time_seconds=elapsed,
            total_chunks_indexed=chunk_count,
            total_unique_sources=len(global_refs),
            average_confidence=avg_conf,
            reflection_count=reflection_count,
            graph_stats=graph_stats,
        )

        bundle = ReportBundle(
            metadata=metadata,
            markdown=markdown,
            sections=final_sections,
            references=global_refs,
            diagrams=diagram_map,
        )

        if persist:
            self.storage.save_bundle(bundle)

        self._progress(1.0, "Report generation complete!")
        self._log(
            f"Completed in {elapsed:.2f}s | Avg Confidence: {avg_conf:.2f} | "
            f"Unique References: {len(global_refs)} | Reflections: {reflection_count}"
        )
        return bundle

    def _assemble_markdown(
        self,
        sections: list[SectionResult],
        diagram_map: dict[str, list[str]],
        global_refs: list[Citation],
    ) -> str:
        parts: list[str] = [f"# {self.topic}\n"]

        # Table of Contents
        parts.append("## Table of Contents\n")
        for idx, sec in enumerate(sections, start=1):
            anchor = re.sub(r"[^a-z0-9\- ]", "", sec.title.lower()).replace(" ", "-")
            parts.append(f"- [{idx}. {sec.title}](#{idx}-{anchor})")
        parts.append("")

        # List of Figures
        if any(diagram_map.values()):
            parts.append("## List of Figures\n")
            fig_num = 1
            for idx, sec in enumerate(sections, start=1):
                for diag_path in diagram_map.get(sec.title, []):
                    name = Path(diag_path).stem.replace("_", " ").title()
                    parts.append(f"- Figure {fig_num}: {name} (Section {idx}. {sec.title})")
                    fig_num += 1
            parts.append("")

        # Sections
        for idx, sec in enumerate(sections, start=1):
            parts.append(f"## {idx}. {sec.title}\n")
            parts.append(f"{sec.content}\n")

        # Unified Deduplicated References
        if global_refs:
            parts.append("## References\n")
            for ref in global_refs:
                label = ref.title if ref.title and ref.title != ref.source else ref.source
                parts.append(f"**[{ref.number}]** {label} — *{ref.source}*\n")

        return "\n".join(parts).strip() + "\n"
