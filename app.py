import streamlit as st
import time
import io
import re
import os
import json
import pandas as pd
from datetime import datetime
from src.workflow import ReportWorkflow

# --- Memory Storage Setup ---
HISTORY_DIR = "history"
INDEX_FILE = os.path.join(HISTORY_DIR, "history_index.json")

os.makedirs(HISTORY_DIR, exist_ok=True)

def save_report_to_history(topic, report, citations, diagrams, gen_time):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{timestamp}.json"
    filepath = os.path.join(HISTORY_DIR, filename)
    
    # Save the heavy data file
    data = {
        "topic": topic,
        "report": report,
        "citations": citations,
        "diagrams": diagrams,
        "gen_time": gen_time,
        "timestamp": timestamp
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    # Update the lightweight index file for O(1) sidebar rendering
    index_data = []
    if os.path.exists(INDEX_FILE):
        try:
            with open(INDEX_FILE, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
        except Exception:
            pass
            
    index_data.insert(0, {"filename": filename, "topic": topic, "timestamp": timestamp})
    
    with open(INDEX_FILE, 'w', encoding='utf-8') as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)

def load_history_index():
    """Loads only the lightweight index file, preventing heavy disk I/O bottlenecks."""
    if os.path.exists(INDEX_FILE):
        try:
            with open(INDEX_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return []

def load_specific_report(filename):
    """Lazy-loads the heavy report data from disk only when clicked."""
    try:
        with open(os.path.join(HISTORY_DIR, filename), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Failed to load report: {e}")
        return None
try:
    from docx import Document as DocxDocument
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    print("WARNING: python-docx not installed. Install with: pip install python-docx")

st.set_page_config(page_title="Academic Report Generator", page_icon="", layout="wide")

# Custom CSS for Grok-style UI
st.markdown("""
<style>
    /* Base Theme with Animated Geometric Background Grid */
    .stApp {
        background-color: #000000;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, sans-serif;
        
        /* 1. Top glow, 2. Horizontal grid lines, 3. Vertical grid lines */
        background-image: 
            radial-gradient(circle at 50% 0%, rgba(78, 205, 196, 0.1), transparent 50%),
            linear-gradient(rgba(255, 255, 255, 0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.04) 1px, transparent 1px);
        background-size: 100% 100%, 40px 40px, 40px 40px;
        background-position: 0 0, 0 0, 0 0;
        animation: gridPan 20s linear infinite;
    }
    
    @keyframes gridPan {
        0% { background-position: 0 0, 0 0, 0 0; }
        100% { background-position: 0 0, 40px 40px, 40px 40px; }
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Grok style Header */
    .main-header {
        font-size: 3.8rem;
        font-weight: 900;
        letter-spacing: -1.5px;
        color: #ffffff;
        text-align: center;
        margin-top: 2rem;
        margin-bottom: 0.2rem;
        animation: glow 3s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { text-shadow: 0 0 10px rgba(255,255,255,0.05), 0 0 20px rgba(255,255,255,0.05); }
        to { text-shadow: 0 0 20px rgba(255,255,255,0.15), 0 0 30px rgba(255,255,255,0.15); }
    }
    
    /* Subtitle */
    .subtitle {
        text-align: center; 
        color: #71717a; 
        margin-bottom: 20px;
        font-family: 'Courier New', monospace;
        letter-spacing: 0.5px;
        font-size: 0.9rem;
        text-transform: uppercase;
    }

    /* Unified Chat Input Row */
    [data-testid="stHorizontalBlock"] {
        background-color: #2f2f2f;
        border-radius: 35px;
        padding: 5px 10px;
        align-items: center;
        border: 1px solid #404040;
    }

    /* Make text input blend seamlessly into the row */
    .stTextInput > div > div > input {
        background-color: transparent !important;
        border: none !important;
        color: #ffffff !important;
        padding: 10px 15px !important;
        font-size: 1.1rem !important;
        box-shadow: none !important;
    }
    .stTextInput > div > div > input:focus {
        border: none !important;
        box-shadow: none !important;
    }
    
    /* Popover + button styling */
    [data-testid="stPopover"] > button {
        background-color: transparent !important;
        border: none !important;
        border-radius: 50% !important;
        width: 40px !important;
        height: 40px !important;
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 0 !important;
        padding: 0 !important;
    }
    [data-testid="stPopover"] > button:hover {
        background-color: #404040 !important;
    }
    
    /* Hide all default Streamlit text and SVGs (like the dropdown arrow) */
    [data-testid="stPopover"] > button * {
        display: none !important;
    }
    
    /* Inject a perfect + icon manually */
    [data-testid="stPopover"] > button::after {
        content: "+";
        font-size: 32px;
        color: #a1a1aa;
        font-family: 'Courier New', monospace;
        font-weight: 300;
        line-height: 0;
        margin-top: -4px;
        display: block;
    }
    [data-testid="stPopover"] > button:hover::after {
        color: #ffffff;
    }

    /* Buttons */
    .stButton > button {
        background-color: #ffffff !important;
        color: #000000 !important;
        font-weight: 800 !important;
        border-radius: 20px !important;
        border: none !important;
        padding: 10px 24px !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        font-size: 0.9rem;
        width: 100%;
        height: 40px !important;
    }
    .stButton > button:hover {
        background-color: #e4e4e7 !important;
        transform: scale(1.02);
        box-shadow: 0 4px 20px rgba(255, 255, 255, 0.25) !important;
    }
    
    /* Status Box / Console Log */
    .status-box {
        background-color: #050505;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #18181b;
        border-left: 3px solid #ffffff;
        font-family: 'JetBrains Mono', 'Courier New', monospace;
        margin-bottom: 20px;
        max-height: 400px;
        overflow-y: auto;
        font-size: 0.85rem;
        color: #a1a1aa;
        box-shadow: inset 0 0 20px rgba(0,0,0,0.8);
    }
    
    /* Markdown Typography */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #ffffff;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    
    /* SIDEBAR STYLING (Grok/ChatGPT layout) */
    [data-testid="stSidebar"] {
        background-color: #050505 !important;
        border-right: 1px solid #18181b !important;
    }
    /* Style for sidebar nav items */
    .sidebar-nav-item {
        color: #e2e8f0;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-radius: 12px;
        cursor: pointer;
        transition: background 0.2s;
        display: flex;
        align-items: center;
        gap: 15px;
    }
    .sidebar-nav-item:hover {
        background-color: #1a1a1a;
    }
    .sidebar-nav-item.active {
        background-color: #1f1f1f;
    }
    
    /* Override Streamlit expander in sidebar */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: transparent !important;
        border: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] > div:first-child p {
        font-weight: 800;
        font-size: 1.1rem;
    }
    
    /* Sidebar History Streamlit Buttons */
    [data-testid="stSidebar"] .stButton > button {
        background-color: transparent !important;
        color: #a1a1aa !important;
        border: none !important;
        justify-content: flex-start !important;
        padding: 8px 12px !important;
        font-weight: 500 !important;
        height: auto !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #1a1a1a !important;
        color: white !important;
        transform: none !important;
        box-shadow: none !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">Academic Research Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Autonomous Pipeline &bull; GraphRAG &bull; NLI Verification &bull; Vision Analysis</div>', unsafe_allow_html=True)

# --- Session State ---
if "report" not in st.session_state:
    st.session_state.report = None
if "citations" not in st.session_state:
    st.session_state.citations = None
if "gen_time" not in st.session_state:
    st.session_state.gen_time = None
if "diagrams" not in st.session_state:
    st.session_state.diagrams = None

# --- SIDEBAR (Grok Style) ---
with st.sidebar:
    st.markdown("""
    <div style="font-size: 2.2rem; font-weight: 900; margin-bottom: 30px; letter-spacing: -1px;">&#129680; Agent</div>
    <div class="sidebar-nav-item">&#128269; Search</div>
    <div class="sidebar-nav-item active">&#128221; Chat</div>
    <div class="sidebar-nav-item">&#127897; Voice</div>
    <div class="sidebar-nav-item">&#128444; Imagine <span style="color: #3b82f6; font-size: 24px; line-height: 0;">&bull;</span></div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("Projects", expanded=True):
        st.markdown("<div style='color: #a1a1aa; cursor: pointer; padding: 5px 0;'>&#10133; New Project</div>", unsafe_allow_html=True)
        
    with st.expander("History", expanded=True):
        history_index = load_history_index()
        if not history_index:
            st.markdown("<div style='color: #52525b; font-size: 0.9rem;'>No history yet</div>", unsafe_allow_html=True)
        else:
            for item in history_index:
                short_topic = item['topic'][:28] + "..." if len(item['topic']) > 28 else item['topic']
                # Render history item as a button
                if st.button(short_topic, key=f"hist_{item['filename']}", use_container_width=True):
                    # Lazy load the massive file only when the user explicitly clicks the button
                    report_data = load_specific_report(item['filename'])
                    if report_data:
                        st.session_state.report = report_data.get('report')
                        st.session_state.citations = report_data.get('citations')
                        st.session_state.diagrams = report_data.get('diagrams')
                        st.session_state.topic = report_data.get('topic')
                        st.session_state.gen_time = report_data.get('gen_time', 0)
            
            st.markdown("<div style='color: #71717a; cursor: pointer; padding-top: 10px; font-size: 0.9rem;'>See all</div>", unsafe_allow_html=True)

# --- Diagram section name mapping ---
DIAGRAM_LABELS = {
    "Requirement Analysis (SRS)": ["Use Case Diagram"],
    "Proposed System": ["Report Generation Pipeline"],
    "System Architecture & Design": ["System Architecture Diagram", "Data Flow Diagram"],
    "Testing": ["Testing Strategy Diagram"],
}


def add_markdown_runs(p, text):
    """Helper to add text to a python-docx paragraph while respecting bold and italic markdown."""
    # Matches **bold**, *italic*, __bold__, _italic_
    parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|__.*?__|_.*?_)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith('__') and part.endswith('__'):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith('*') and part.endswith('*'):
            p.add_run(part[1:-1]).italic = True
        elif part.startswith('_') and part.endswith('_'):
            p.add_run(part[1:-1]).italic = True
        else:
            p.add_run(part)

def convert_report_to_docx(report_text, topic, diagram_map=None):
    """Convert the Markdown report into a Word document with embedded diagrams, formatting, and tables."""
    doc = DocxDocument()
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    
    lines = report_text.split('\n')
    current_section = ""
    
    in_table = False
    table_lines = []
    
    def render_table():
        if not table_lines: return
        rows = []
        for line in table_lines:
            # Skip markdown table separator lines like |---|---|
            if re.match(r'^\|?[\s\-:|]+\|?$', line.strip()):
                continue
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            rows.append(cells)
            
        if rows:
            num_cols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=num_cols)
            table.style = 'Table Grid'
            for row_idx, row_data in enumerate(rows):
                for col_idx, cell_text in enumerate(row_data):
                    if col_idx < num_cols:
                        cell = table.cell(row_idx, col_idx)
                        cell.text = ''  # Clear existing text
                        p = cell.paragraphs[0]
                        add_markdown_runs(p, cell_text)
                        
                        # Bold the header row
                        if row_idx == 0:
                            for run in p.runs:
                                run.bold = True
        table_lines.clear()
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_table:
                render_table()
                in_table = False
            continue
            
        if stripped.startswith('|'):
            in_table = True
            table_lines.append(stripped)
            continue
        elif in_table:
            render_table()
            in_table = False
            
        if stripped.startswith('# ') and not stripped.startswith('## '):
            title_text = stripped.lstrip('# ').strip()
            heading = doc.add_heading(title_text, level=0)
            heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith('## '):
            heading_text = stripped.lstrip('# ').strip()
            doc.add_heading(heading_text, level=1)
            # Extract section name (remove number prefix like "1. ")
            current_section = re.sub(r'^\d+\.\s*', '', heading_text)
            
            # Insert diagrams for this section
            if diagram_map and current_section in diagram_map:
                for diag_path in diagram_map[current_section]:
                    if os.path.exists(diag_path):
                        doc.add_picture(diag_path, width=Inches(6))
                        last_paragraph = doc.paragraphs[-1]
                        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        
        elif stripped.startswith('### '):
            heading_text = stripped.lstrip('# ').strip()
            doc.add_heading(heading_text, level=2)
        else:
            p = doc.add_paragraph()
            add_markdown_runs(p, stripped)
    
    if in_table:
        render_table()
    
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def display_report_with_diagrams(report_text, diagram_map):
    """Display report markdown with diagrams inserted at relevant sections."""
    if not diagram_map:
        st.markdown(report_text)
        return
    
    # Split report by ## headers
    parts = re.split(r'(## \d+\..+)', report_text)
    
    for part in parts:
        if not part.strip():
            continue
        
        st.markdown(part)
        
        # Check if this is a section header that has diagrams
        if part.startswith('## '):
            # Extract section name (remove "## 8. " prefix)
            section_name = re.sub(r'^## \d+\.\s*', '', part).strip()
            
            if section_name in diagram_map:
                labels = DIAGRAM_LABELS.get(section_name, [])
                for idx, diag_path in enumerate(diagram_map[section_name]):
                    if os.path.exists(diag_path):
                        label = labels[idx] if idx < len(labels) else f"Figure {idx+1}"
                        st.image(diag_path, caption=label, use_column_width=True)


# --- Layout (ChatGPT Style) ---
st.markdown("<br>", unsafe_allow_html=True)

# Centered Input Area
input_col1, input_col2, input_col3 = st.columns([1, 10, 2])

with input_col1:
    with st.popover("+"):
        st.markdown("**Upload Context Files**")
        uploaded_files = st.file_uploader("Drop PDFs, CSVs, or Images", type=['pdf', 'txt', 'csv', 'png', 'jpg', 'jpeg'], accept_multiple_files=True)

with input_col2:
    topic = st.text_input("topic_input", placeholder="Ask anything (e.g. 'Generate an EDA report on Dementia')", label_visibility="collapsed")

with input_col3:
    generate_btn = st.button("Generate", use_container_width=True, type="primary")

st.markdown("<br><hr style='border-color: #27272a;'>", unsafe_allow_html=True)
    
# --- Generate Report ---
if generate_btn and topic:
    with st.expander("Processing Logs (Terminal)", expanded=True):
        status_container = st.empty()
        with status_container.container():
            log_messages = []
            
            def update_status(msg):
                log_messages.append(f"> {msg}")
                display_text = "<br>".join(log_messages[-15:])
                st.markdown(f'<div class="status-box">{display_text}</div>', unsafe_allow_html=True)
                
            workflow = ReportWorkflow(topic=topic, uploaded_files=uploaded_files, status_callback=update_status)
            
            with st.spinner("Executing Hierarchical Planning & Generation across 13 sections..."):
                start_time = time.time()
                report, citations, diagrams = workflow.run()
                end_time = time.time()
            
            st.session_state.report = report
            st.session_state.citations = citations
            st.session_state.diagrams = diagrams
            st.session_state.gen_time = end_time - start_time
            st.session_state.topic = topic
            
            # Save to Memory automatically
            save_report_to_history(topic, report, citations, diagrams, st.session_state.gen_time)
                
elif generate_btn and not topic:
    st.error("Please enter a research topic first.")

# --- Display Report ---
if st.session_state.report is not None:
    st.success(f"Report generated successfully in {st.session_state.gen_time:.2f} seconds!")
    
    st.markdown("---")
    st.subheader("Generated Report")
    
    # Display report with inline diagrams
    display_report_with_diagrams(
        st.session_state.report,
        st.session_state.diagrams or {}
    )
        
    if st.session_state.citations:
        st.markdown("---")
        st.markdown("### Source Citations")
        st.info(f"**{len(st.session_state.citations)}** sources were retrieved and cited in the report. "
                "Citations appear as **[1]**, **[2]**, etc. inline with the text.")
        
        seen_sources = set()
        for cite in st.session_state.citations:
            source = cite.get('source', 'Unknown')
            if source in seen_sources:
                continue
            seen_sources.add(source)
            title = cite.get('title', source)
            snippet = cite.get('snippet', '')
            marker = cite.get('marker', '')
            
            with st.expander(f"{marker} {title}"):
                st.markdown(f"**Source:** {source}")
                if snippet:
                    st.markdown(f"**Excerpt:** _{snippet[:300]}..._" if len(snippet) > 300 else f"**Excerpt:** _{snippet}_")
    else:
        st.markdown("---")
        st.warning(
            "**No citations in this report.** To get citation-grounded output, either:\n"
            "- **Upload source documents** (PDFs, TXT files) using the ➕ button\n"
            "- **Enable web search** by setting `ENABLE_WEB_SEARCH=true` in `src/config.py` (requires internet)"
        )
    
    # Download as Word Document
    saved_topic = st.session_state.get("topic", "report")
    if DOCX_AVAILABLE:
        docx_bytes = convert_report_to_docx(
            st.session_state.report,
            saved_topic,
            diagram_map=st.session_state.diagrams
        )
        st.download_button(
            label="Download Word Report (.docx)",
            data=docx_bytes,
            file_name=f"{saved_topic.replace(' ', '_')}_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )
    else:
        st.download_button(
            label="Download Markdown Report (.md)",
            data=st.session_state.report,
            file_name=f"{saved_topic.replace(' ', '_')}_report.md",
            mime="text/markdown",
            use_container_width=True
        )
