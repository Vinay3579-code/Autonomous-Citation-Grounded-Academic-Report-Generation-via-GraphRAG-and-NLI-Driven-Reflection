"""Citation-Grounded Academic Section Generator with strict marker hygiene."""

from __future__ import annotations

import re

from langchain_core.documents import Document

from src.config import get_logger
from src.llm_factory import BaseLLMClient, get_llm
from src.schemas import Citation

logger = get_logger(__name__)

SYSTEM_MSG_WITH_CITATIONS = (
    "You are an expert academic writer producing a rigorous, publication-quality report.\n"
    "Mandatory rules:\n"
    "1. Write formal, precise academic English.\n"
    "2. Supporting evidence passages are labeled [1], [2], [3], etc.\n"
    "3. Ground factual claims by placing the exact marker at the end of sentences that draw "
    "from that evidence (e.g., 'GraphRAG captures multi-hop relations across entities [1].').\n"
    "4. Use ONLY the marker numbers present in the provided evidence. Never invent new citations.\n"
    "5. Do NOT emit LaTeX commands (\\cite, \\ref, \\textbf) or author-year citations like (Smith et al., 2020).\n"
    "6. Do NOT repeat the section heading or include meta-commentary."
)

SYSTEM_MSG_NO_CITATIONS = (
    "You are an expert academic writer producing a rigorous, publication-quality report.\n"
    "Mandatory rules:\n"
    "1. Write formal, precise academic English grounded strictly in the provided project context.\n"
    "2. Do NOT emit any citation markers ([1], [2]), LaTeX commands, or fabricated author-year references.\n"
    "3. Do NOT repeat the section heading or include meta-commentary."
)


def _build_user_msg(
    overall_topic: str,
    section_title: str,
    section_desc: str,
    project_data: str,
    context_str: str,
    has_evidence: bool,
    format_hint: str = "paragraph",
) -> str:
    msg = (
        f"Write the '{section_title}' section for an academic report titled '{overall_topic}'.\n\n"
        f"Section objective: {section_desc}\n\n"
        f"Project context:\n{project_data}\n\n"
    )

    if has_evidence:
        msg += (
            "Supporting evidence (cite relevant facts using [1], [2], etc. at sentence ends):\n"
            f"{context_str}\n\n"
            "Write 2 to 4 well-developed paragraphs and cite the retrieved evidence faithfully."
        )
    else:
        msg += (
            "No external evidence snippets were retrieved for this section.\n"
            "Write focused technical content based on the project context and domain knowledge. "
            "Do NOT fabricate any citations."
        )

    if format_hint == "bullets":
        msg += (
            "\n\nFORMATTING REQUIREMENT: Present this section as a structured Markdown bulleted list "
            "using `- **Point**: explanation` items."
        )
    elif format_hint == "table":
        msg += (
            "\n\nFORMATTING REQUIREMENT: Include a brief introductory paragraph followed by a "
            "clean GitHub-Flavored Markdown comparison/metrics table (`| Column | ... |`)."
        )
    elif format_hint == "bullets_table":
        msg += (
            "\n\nFORMATTING REQUIREMENT: Combine a concise Markdown table with structured bullet points."
        )

    return msg


def _truncate_degeneration(text: str) -> str:
    """Detect repetitive word-salad degeneration in prose lines while preserving tables/lists."""
    clean_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(("|", "-", "*", "#")):
            clean_lines.append(line)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", line)
        line_clean_end = len(sentences)

        for idx, sent in enumerate(sentences):
            words = sent.lower().split()
            if len(words) < 12:
                continue
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.42 or len(words) > 120 or sum(len(w) > 45 for w in words) >= 2:
                line_clean_end = idx
                break

        if line_clean_end < len(sentences):
            truncated = " ".join(sentences[:line_clean_end]).strip()
            if truncated and truncated[-1] not in ".!?":
                truncated += "."
            if truncated:
                clean_lines.append(truncated)
            break
        clean_lines.append(line)

    return "\n".join(clean_lines)


def _fix_spacing(text: str) -> str:
    """Remove garbage concatenated alpha blocks longer than 50 chars while keeping URLs."""
    fixed_lines: list[str] = []
    for line in text.split("\n"):
        if line.strip().startswith("|"):
            fixed_lines.append(line)
            continue
        words = line.split(" ")
        kept: list[str] = []
        for word in words:
            if word.startswith(("http://", "https://")):
                kept.append(word)
                continue
            alpha_only = re.sub(r"[^\w]", "", word)
            if len(alpha_only) > 50 and alpha_only.isalpha():
                continue
            kept.append(word)
        fixed_lines.append(" ".join(kept))
    return "\n".join(fixed_lines)


def clean_output(text: str, valid_markers: set[str] | None = None) -> str:
    """Sanitize LLM output: strip artifacts & fabricated citations while preserving valid markers."""
    if not text:
        return ""

    # 1. Strip local chat template tokens
    text = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|system\|>.*?</s>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|user\|>.*?</s>", "", text, flags=re.DOTALL)
    for token in ("<|assistant|>", "<|im_start|>", "<|im_end|>", "</s>", "<|endoftext|>"):
        text = text.replace(token, "")

    # 2. Strip LaTeX wrappers
    text = re.sub(r"\\cite\w*\{[^}]*\}", "", text)
    text = re.sub(r"\\textit\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\ref\*?\{[^}]*\}", "", text)
    text = re.sub(r"\\footnote\{[^}]*\}", "", text)
    text = re.sub(r"\\url\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", text)
    text = re.sub(r"\\par\b", "", text)

    # 3. Validate numbered citation markers against real retrieved sources
    text = re.sub(r"\[citation needed\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[Reference[s]? omitted\]", "", text, flags=re.IGNORECASE)

    if valid_markers:
        text = re.sub(
            r"\[\d+\]",
            lambda m: m.group(0) if m.group(0) in valid_markers else "",
            text,
        )
    else:
        text = re.sub(r"\[\d+\]", "", text)

    # 4. Strip fabricated (Author et al., Year) inline references
    text = re.sub(r"\(\s*[A-Z][a-zA-Z\-]+\s+et\s+al\.,?\s*\d{0,4}\s*\)", "", text)
    text = re.sub(r"\(\s*[A-Z][a-zA-Z\-]+\s*&\s*[A-Z][a-zA-Z\-]+,?\s*\d{4}\s*\)", "", text)
    text = re.sub(r"\(\s*[A-Z][a-zA-Z\-]+,\s*\d{4}\s*\)", "", text)

    # 5. Remove meta-instruction / placeholder leakage
    meta_patterns = [
        r"^\s*\[Insert.*?\].*$",
        r"^\s*\[List here\].*$",
        r"^\s*(Section Content|Section Title|Instructions|Formatting)\s*:.*$",
    ]
    for pattern in meta_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE | re.IGNORECASE)

    # 6. Deduplicate consecutive identical lines
    cleaned_lines: list[str] = []
    prev_stripped: str | None = None
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            prev_stripped = None
            continue
        if stripped == prev_stripped:
            continue
        prev_stripped = stripped
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = _truncate_degeneration(result)
    result = _fix_spacing(result)

    # 7. Normalize spacing around punctuation (leaving markdown tables intact)
    normalized_lines: list[str] = []
    for line in result.split("\n"):
        if line.strip().startswith("|"):
            normalized_lines.append(line)
        else:
            line = re.sub(r"  +", " ", line)
            line = re.sub(r" ([.,;:!?])", r"\1", line)
            line = re.sub(r"\(\s*\)", "", line)
            normalized_lines.append(line)

    return "\n".join(normalized_lines).strip()


# Backwards compatibility alias
_clean_output = clean_output


def generate_section_content(
    overall_topic: str,
    section_title: str,
    section_desc: str,
    context_docs: list[Document],
    project_data: str,
    format_hint: str = "paragraph",
    llm: BaseLLMClient | None = None,
) -> tuple[str, list[Citation]]:
    """Generate citation-grounded prose/tables/bullets for a single report section."""
    client = llm or get_llm()

    context_parts: list[str] = []
    citations: list[Citation] = []
    valid_markers: set[str] = set()
    has_evidence = len(context_docs) > 0

    for idx, doc in enumerate(context_docs, start=1):
        marker = f"[{idx}]"
        source = str(doc.metadata.get("source", "Unknown Source"))
        title = str(doc.metadata.get("title", source))
        source_type = str(doc.metadata.get("type", "document"))
        snippet = doc.page_content[:700].replace("\n", " ").strip()
        context_parts.append(f"{marker} Source: {title}\nExcerpt: {snippet}")
        valid_markers.add(marker)
        citations.append(
            Citation(
                number=idx,
                marker=marker,
                source=source,
                title=title,
                snippet=snippet[:240],
                source_type=source_type,
            )
        )

    context_str = "\n\n".join(context_parts) if has_evidence else "No supporting evidence available."
    project_data_trunc = (
        project_data[:2500] if project_data else "No uploaded project documents provided."
    )

    system_msg = SYSTEM_MSG_WITH_CITATIONS if has_evidence else SYSTEM_MSG_NO_CITATIONS
    user_msg = _build_user_msg(
        overall_topic=overall_topic,
        section_title=section_title,
        section_desc=section_desc,
        project_data=project_data_trunc,
        context_str=context_str,
        has_evidence=has_evidence,
        format_hint=format_hint,
    )

    raw_response = client.generate(system_msg, user_msg)
    content = clean_output(raw_response, valid_markers if has_evidence else None)

    # Keep only citations actually referenced in the generated content
    referenced_markers = set(re.findall(r"\[\d+\]", content))
    if has_evidence:
        citations = [c for c in citations if c.marker in referenced_markers]

    if len(content.strip()) < 60:
        content = (
            f"This section addresses {section_desc.lower()} for {overall_topic}. "
            "Detailed architectural parameters and empirical evidence are synthesized from the "
            "indexed project materials and supporting documentation."
        )
        citations = []

    return content, citations
