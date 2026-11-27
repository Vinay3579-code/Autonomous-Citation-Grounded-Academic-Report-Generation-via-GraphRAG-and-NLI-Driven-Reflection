"""Production Streamlit Frontend for Autonomous Citation-Grounded Academic Report Generation."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import __version__
from src.config import config
from src.diagram_generator import DIAGRAM_LABELS
from src.exporters import export_report
from src.llm_factory import LLMProviderError
from src.planner import TEMPLATES
from src.schemas import ReportBundle, RunConfig
from src.storage import ReportStorage
from src.workflow import ReportWorkflow

st.set_page_config(
    page_title="Academic Report Generator | GraphRAG + NLI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean Modern Academic Styling ---
st.markdown(
    """
<style>
    .stApp {
        background-color: #090b10;
        color: #e2e8f0;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(90deg, #ffffff 0%, #60a5fa 55%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .log-console {
        background-color: #0d1117;
        border: 1px solid #1f2937;
        border-left: 3px solid #3b82f6;
        border-radius: 8px;
        padding: 14px;
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        font-size: 0.82rem;
        color: #cbd5e1;
        max-height: 280px;
        overflow-y: auto;
    }
</style>
""",
    unsafe_allow_html=True,
)

storage = ReportStorage()

if "active_bundle" not in st.session_state:
    st.session_state.active_bundle = None

# --- Sidebar: Live Pipeline Configuration & History ---
with st.sidebar:
    st.markdown(f"### 🎓 GraphRAG Research Agent `v{__version__}`")
    st.caption("Citation-Grounded Generation + NLI Reflection")
    st.divider()

    st.subheader("Model & Provider")
    provider = st.selectbox(
        "LLM Provider",
        options=["gemini", "openai_compatible", "local_hf"],
        index=["gemini", "openai_compatible", "local_hf"].index(
            config.llm_provider if config.llm_provider in {"gemini", "openai_compatible", "local_hf"} else "gemini"
        ),
        help="Google Gemini is recommended for fast cloud text + multimodal vision.",
    )

    default_models = {
        "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "openai_compatible": ["gpt-4o-mini", "llama-3.3-70b-versatile", "qwen2.5:7b"],
        "local_hf": ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
    }
    model_choice = st.selectbox("Model", options=default_models[provider] + ["Custom..."])
    if model_choice == "Custom...":
        model_name = st.text_input("Custom Model ID", value=config.llm_model)
    else:
        model_name = model_choice

    env_key_present = bool(
        (provider == "gemini" and config.google_api_key)
        or (provider == "openai_compatible" and config.openai_api_key)
    )
    api_key_input = ""
    if provider in {"gemini", "openai_compatible"}:
        api_key_input = st.text_input(
            f"{'Gemini' if provider == 'gemini' else 'API'} Key",
            type="password",
            placeholder="Loaded from .env" if env_key_present else "Paste API key...",
            help="Leave blank to use GEMINI_API_KEY / GOOGLE_API_KEY from .env.",
        )
        if env_key_present and not api_key_input:
            st.success("API key detected in environment.", icon="✅")

    st.divider()
    st.subheader("Report & Verification Settings")
    template_keys = list(TEMPLATES.keys())
    template_key = st.selectbox(
        "Document Template",
        options=template_keys,
        format_func=lambda k: TEMPLATES[k]["label"],
    )

    all_section_titles = [s["title"] for s in TEMPLATES[template_key]["sections"]]
    selected_sections = st.multiselect(
        "Sections to Generate",
        options=all_section_titles,
        default=all_section_titles,
        help="Deselect chapters for faster targeted drafts.",
    )

    confidence_threshold = st.slider(
        "NLI Confidence Threshold",
        min_value=0.40,
        max_value=0.95,
        value=float(config.confidence_threshold),
        step=0.05,
        help="Sections scoring below this trigger query reformulation and regeneration.",
    )
    max_retries = st.slider(
        "Max Reflection Retries",
        min_value=1,
        max_value=4,
        value=int(config.max_reflection_retries),
    )
    enable_web_search = st.toggle(
        "Live Web Grounding (DuckDuckGo)",
        value=bool(config.enable_web_search),
    )
    generate_diagrams = st.toggle("Generate Academic Diagrams", value=True)

    st.divider()
    st.subheader("Saved Report History")
    history_items = storage.list_reports()
    if not history_items:
        st.caption("No saved reports yet.")
    else:
        for item in history_items[:15]:
            rid = item["report_id"]
            short_topic = item["topic"][:30] + ("..." if len(item["topic"]) > 30 else "")
            col_load, col_del = st.columns([5, 1])
            with col_load:
                if st.button(
                    f"📄 {short_topic}",
                    key=f"load_{rid}",
                    use_container_width=True,
                    help=f"Avg NLI: {item.get('average_confidence', 0):.2f} | Sources: {item.get('total_unique_sources', 0)}",
                ):
                    loaded = storage.load_bundle(rid)
                    if loaded is not None:
                        st.session_state.active_bundle = loaded
            with col_del:
                if st.button("🗑", key=f"del_{rid}", help="Delete report"):
                    storage.delete_report(rid)
                    if (
                        st.session_state.active_bundle is not None
                        and st.session_state.active_bundle.metadata.report_id == rid
                    ):
                        st.session_state.active_bundle = None
                    st.rerun()


def render_report_with_diagrams(bundle: ReportBundle) -> None:
    """Render Markdown sections with embedded PNG diagrams placed cleanly beneath headers."""
    if not bundle.diagrams:
        st.markdown(bundle.markdown)
        return

    parts = re.split(r"(^## \d+\..+$)", bundle.markdown, flags=re.MULTILINE)
    for part in parts:
        if not part.strip():
            continue
        st.markdown(part)
        if part.startswith("## "):
            sec_name = re.sub(r"^## \d+\.\s*", "", part).strip()
            diag_paths = bundle.diagrams.get(sec_name, [])
            labels = DIAGRAM_LABELS.get(sec_name, [])
            for idx, diag_path in enumerate(diag_paths):
                if os.path.exists(diag_path):
                    caption = (
                        labels[idx]
                        if idx < len(labels)
                        else Path(diag_path).stem.replace("_", " ").title()
                    )
                    st.image(diag_path, caption=caption, use_container_width=True)


# --- Header ---
st.markdown('<div class="hero-title">Autonomous Academic Report Generator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Hybrid GraphRAG + FAISS Retrieval &bull; Sentence-Level NLI Reflection &bull; Gemini Multimodal Vision &bull; DOCX / PDF / LaTeX Export</div>',
    unsafe_allow_html=True,
)

# --- Input Form ---
with st.container(border=True):
    topic = st.text_input(
        "Research Topic / Project Title",
        placeholder="e.g., Autonomous Citation-Grounded Academic Report Generation via GraphRAG and NLI-Driven Reflection",
    )
    uploaded_files = st.file_uploader(
        "Upload Multimodal Context Sources (PDF, TXT, MD, CSV datasets, PNG/JPG figures)",
        type=["pdf", "txt", "md", "csv", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    col_btn, col_hint = st.columns([2, 5])
    with col_btn:
        generate_clicked = st.button("🚀 Generate Verified Report", type="primary", use_container_width=True)
    with col_hint:
        st.caption(
            f"Active template: **{TEMPLATES[template_key]['label']}** · "
            f"Sections: **{len(selected_sections)}** · Provider: **{provider} ({model_name})**"
        )

# --- Execution ---
if generate_clicked:
    if not topic.strip():
        st.error("Please enter a research topic before generating.")
    elif not selected_sections:
        st.error("Select at least one section in the sidebar.")
    else:
        progress_bar = st.progress(0.0, text="Initializing workflow...")
        log_box = st.empty()
        log_lines: list[str] = []

        def on_status(msg: str) -> None:
            log_lines.append(f"&gt; {msg}")
            rendered = "<br>".join(log_lines[-18:])
            log_box.markdown(f'<div class="log-console">{rendered}</div>', unsafe_allow_html=True)

        def on_progress(frac: float, label: str) -> None:
            progress_bar.progress(frac, text=label)

        run_cfg = RunConfig(
            template=template_key,  # type: ignore[arg-type]
            llm_provider=provider,  # type: ignore[arg-type]
            llm_model=model_name,
            api_key=api_key_input or None,
            enable_web_search=enable_web_search,
            confidence_threshold=confidence_threshold,
            max_retries=max_retries,
            generate_diagrams=generate_diagrams,
            selected_sections=selected_sections,
        )

        try:
            workflow = ReportWorkflow(
                topic=topic.strip(),
                uploaded_files=uploaded_files or [],
                run_config=run_cfg,
                status_callback=on_status,
                progress_callback=on_progress,
                storage=storage,
            )
            bundle = workflow.run(persist=True)
            st.session_state.active_bundle = bundle
            st.success(
                f"Report generated in **{bundle.metadata.generation_time_seconds:.1f}s** "
                f"with average confidence **{bundle.metadata.average_confidence:.2f}**."
            )
        except LLMProviderError as exc:
            st.error(f"LLM Configuration Error: {exc}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Generation failed: {exc}")

# --- Report Viewer & Analytics ---
bundle: ReportBundle | None = st.session_state.active_bundle
if bundle is not None:
    meta = bundle.metadata
    st.divider()

    # KPI Summary Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Avg NLI Confidence", f"{meta.average_confidence:.2f}")
    k2.metric("Unique Citations", str(meta.total_unique_sources))
    k3.metric("Graph Nodes / Edges", f"{meta.graph_stats.nodes} / {meta.graph_stats.edges}")
    k4.metric("Reflection Retries", str(meta.reflection_count))
    k5.metric("Generation Time", f"{meta.generation_time_seconds:.1f}s")

    # Export Action Bar
    slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", meta.topic).strip("_")[:50] or "report"
    exp_cols = st.columns(5)
    for col, (label, fmt) in zip(
        exp_cols,
        [
            ("⬇ Word (.docx)", "docx"),
            ("⬇ PDF (.pdf)", "pdf"),
            ("⬇ LaTeX (.tex)", "tex"),
            ("⬇ Markdown (.md)", "md"),
            ("⬇ Audit (.json)", "json"),
        ],
        strict=True,
    ):
        with col:
            try:
                data, mime, ext = export_report(bundle, fmt)
                st.download_button(
                    label=label,
                    data=data,
                    file_name=f"{slug}.{ext}",
                    mime=mime,
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.button(f"{label} (unavailable)", disabled=True, use_container_width=True, help=str(exc))

    tab_report, tab_audit, tab_graph, tab_refs = st.tabs(
        ["📑 Report", "🔬 NLI Verification Audit", "🕸 Knowledge Graph", "📚 Grounded References"]
    )

    with tab_report:
        render_report_with_diagrams(bundle)

    with tab_audit:
        st.subheader("Per-Section 4-Pillar Faithfulness Breakdown")
        rows = []
        for sec in bundle.sections:
            ev = sec.evaluation
            rows.append(
                {
                    "Section": sec.title,
                    "NLI Consistency": ev.consistency_nli if ev else None,
                    "Evidence Support": ev.evidence_support if ev else None,
                    "Citation Coverage": ev.citation_coverage if ev else None,
                    "Structure": ev.structural_completeness if ev else None,
                    "Overall": ev.overall_confidence if ev else None,
                    "Attempts": ev.attempts if ev else 1,
                    "Reflected": "Yes" if (ev and ev.reflection_triggered) else "No",
                    "Mode": ev.verification_mode if ev else "n/a",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Sentence-Level Claim Verification")
        for sec in bundle.sections:
            ev = sec.evaluation
            if ev and ev.verified_claims:
                with st.expander(
                    f"{sec.title} — {len(ev.verified_claims)} verified claims (NLI: {ev.consistency_nli:.2f})"
                ):
                    for claim in ev.verified_claims:
                        badge = (
                            "🟢 ENTAILED"
                            if claim.label == "entailed"
                            else ("🔴 CONTRADICTED" if claim.label == "contradicted" else "🟡 NEUTRAL")
                        )
                        st.markdown(
                            f"**{badge}** (E={claim.entailment:.2f}, N={claim.neutral:.2f}, C={claim.contradiction:.2f}) — {claim.sentence}"
                        )

    with tab_graph:
        gs = meta.graph_stats
        st.subheader(f"GraphRAG Knowledge Graph ({gs.nodes} Nodes · {gs.edges} Edges)")
        if gs.sample_triplets:
            df_graph = pd.DataFrame(
                gs.sample_triplets, columns=["Source Entity", "Relationship", "Target Entity"]
            )
            st.dataframe(df_graph, use_container_width=True, hide_index=True)
        else:
            st.info("No entity-relationship triplets extracted (upload documents or enable web search).")

    with tab_refs:
        if bundle.references:
            st.info(f"**{len(bundle.references)}** unique grounded sources cited via unified numbering.")
            for ref in bundle.references:
                with st.expander(f"[{ref.number}] {ref.title or ref.source} ({ref.source_type})"):
                    st.markdown(f"**Source:** `{ref.source}`")
                    if ref.snippet:
                        st.markdown(f"> {ref.snippet}")
        else:
            st.warning(
                "No external sources were cited. Upload PDF/TXT/CSV/Image files or enable Live Web Grounding."
            )
