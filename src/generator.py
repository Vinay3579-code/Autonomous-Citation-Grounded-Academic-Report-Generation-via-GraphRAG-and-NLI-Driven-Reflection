from src.llm_factory import get_llm, format_chat_prompt
from langchain_core.documents import Document
import re

SYSTEM_MSG_WITH_CITATIONS = (
    "You are an academic report writer for a university project. "
    "Rules you MUST follow:\n"
    "1. Write plain text paragraphs in formal academic English.\n"
    "2. You are given supporting evidence labeled with markers like [1], [2], [3].\n"
    "3. You MUST cite these sources by placing the marker at the END of sentences that use that information. "
    "For example: 'Knowledge graphs improve semantic understanding [1].'\n"
    "4. Use ONLY the markers provided in the evidence. Do NOT invent new citations.\n"
    "5. No LaTeX commands (no \\cite, \\textit, \\ref). Use only [1], [2] style markers.\n"
    "6. Keep sentences under 40 words. Write 3-4 paragraphs of 4-6 sentences each.\n"
    "7. Do NOT repeat the section title. Do NOT write outlines or instructions."
)

SYSTEM_MSG_NO_CITATIONS = (
    "You are an academic report writer for a university project. "
    "Rules you MUST follow:\n"
    "1. Write ONLY plain text paragraphs in formal academic English.\n"
    "2. No citations, no references, no [1] markers, no LaTeX commands.\n"
    "3. Do NOT invent fake citations like (Smith et al., 2019) or [citation needed].\n"
    "4. Keep sentences under 40 words. Write 3-4 paragraphs of 4-6 sentences each.\n"
    "5. Do NOT repeat the section title. Do NOT write outlines or instructions."
)

def _build_user_msg(overall_topic, section_title, section_desc, project_data, context_str, has_evidence, format_hint="paragraph"):
    """Build the user message for the chat prompt."""
    msg = (
        f"Write the '{section_title}' section for a university project report "
        f"titled '{overall_topic}'.\n\n"
        f"This section should: {section_desc}\n\n"
        f"Project context:\n{project_data}\n\n"
    )
    
    if has_evidence:
        msg += (
            f"Supporting evidence (you MUST cite these using [1], [2] etc. at end of relevant sentences):\n"
            f"{context_str}\n\n"
            f"Write 3-4 paragraphs. Cite every piece of evidence at least once using its marker."
        )
    else:
        msg += (
            f"No supporting evidence is available.\n\n"
            f"Write focused content based on general knowledge. Do NOT make up any citations."
        )
        
    if format_hint == "bullets":
        msg += "\n\nCRITICAL FORMATTING INSTRUCTION: You MUST format your response entirely as a detailed bulleted list using markdown bullet points (-). Do not write long paragraphs."
    elif format_hint == "table":
        msg += "\n\nCRITICAL FORMATTING INSTRUCTION: You MUST format your response primarily as a Markdown table. Include a brief introductory sentence, then the table."
    elif format_hint == "bullets_table":
        msg += "\n\nCRITICAL FORMATTING INSTRUCTION: You MUST format your response using both a Markdown table and bullet points to organize the information clearly."
        
    return msg

def _clean_output(text: str, valid_markers: set = None) -> str:
    """
    Remove artifacts from LLM output while PRESERVING valid citation markers.
    
    Args:
        text: Raw LLM output
        valid_markers: Set of valid citation markers like {'[1]', '[2]'} from real sources.
                       If None, all bracket-number citations are stripped.
    """
    
    # 1. Remove chat template tokens
    text = re.sub(r'<\|im_start\|>.*?<\|im_end\|>', '', text, flags=re.DOTALL)
    text = re.sub(r'<\|system\|>.*?</s>', '', text, flags=re.DOTALL)
    text = re.sub(r'<\|user\|>.*?</s>', '', text, flags=re.DOTALL)
    for token in ['<|assistant|>', '<|im_start|>', '<|im_end|>', '</s>', '<|endoftext|>']:
        text = text.replace(token, '')
    
    # 2. Remove LaTeX commands
    text = re.sub(r'\\cite\w*\{[^}]*\}', '', text)
    text = re.sub(r'\\textit\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\textbf\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\ref\*?\{[^}]*\}', '', text)
    text = re.sub(r'\\footnote\{[^}]*\}', '', text)
    text = re.sub(r'\\url\{[^}]*\}', '', text)
    text = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)
    text = re.sub(r'\\par\b', '', text)
    text = re.sub(r'~', ' ', text)
    
    # 3. Handle citation markers - preserve valid ones, strip fake ones
    text = re.sub(r'\[citation needed\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Reference[s]? omitted\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(\s*-+\s*\)', '', text)
    
    if valid_markers:
        # Keep only markers that correspond to real retrieved sources
        def replace_marker(match):
            marker = match.group(0)
            if marker in valid_markers:
                return marker  # Keep this - it is a real citation
            return ''  # Strip fake/hallucinated markers
        text = re.sub(r'\[\d+\]', replace_marker, text)
    else:
        # No real sources - strip ALL numbered markers (they are all fake)
        text = re.sub(r'\[\d+\]', '', text)
    
    # 4. Remove fake inline citations (Author et al., Year) style - always hallucinated
    text = re.sub(r'\(\s*\w+ et al\.,?\s*\w*\s*\)', '', text)
    text = re.sub(r'\(\s*\w+\s*&\s*\w+,?\s*\d*\s*\)', '', text)
    text = re.sub(r'\(\s*\w+,?\s*\d{4}\s*\)', '', text)
    text = re.sub(r'\(\s*\w+ et al\.\s*,\s*forthcoming\s*\)', '', text, flags=re.IGNORECASE)
    
    # 5. Remove percentage-based outlines
    text = re.sub(r'^.*?\(\d+%\).*?[:]\s*', '', text, flags=re.MULTILINE)
    
    # 6. Remove meta-instruction lines
    meta_patterns = [
        r'^\s*(Ensure|Include|Provide|Make sure|Be sure|Please|Avoid|Remember)[\s:].*$',
        r'^\s*(Section Content|Section Title|Instructions|Attachments|Format|Formatting)[\s:].*$',
        r'^\s*\[Insert.*?\].*$',
        r'^\s*\[List here\].*$',
    ]
    for pattern in meta_patterns:
        text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # 7. Remove prompt leakage
    leak_patterns = [
        r"You are an expert academic writer.*?Content:\s*",
        r"---\s*Structured Project Data\s*---.*?---+\s*",
        r"---\s*Retrieved Information\s*---.*?---+\s*",
    ]
    for pattern in leak_patterns:
        text = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE)
    
    # 8. Remove consecutive duplicate lines
    lines = text.strip().split("\n")
    cleaned_lines = []
    prev_stripped = None
    for line in lines:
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
    result = re.sub(r'\n{3,}', '\n\n', result)
    
    # 9. Truncate degeneration
    result = _truncate_degeneration(result)
    
    # 10. Fix spacing issues
    result = _fix_spacing(result)
    
    # 11. Clean up extra whitespace
    result = re.sub(r'  +', ' ', result)
    result = re.sub(r' ([.,;:!?])', r'\1', result)
    result = re.sub(r'\(\s+', '(', result)
    result = re.sub(r'\s+\)', ')', result)
    result = re.sub(r'\(\s*\)', '', result)
    
    return result.strip()

def _truncate_degeneration(text: str) -> str:
    """Detect when text devolves into word salad and truncate cleanly."""
    lines = text.split('\n')
    clean_lines = []
    
    for line in lines:
        if line.strip().startswith('|') or line.strip().startswith('-') or line.strip().startswith('*') or line.strip().startswith('#'):
            clean_lines.append(line)
            continue
            
        sentences = re.split(r'(?<=[.!?])\s+', line)
        line_clean_end = len(sentences)
        
        for i, sent in enumerate(sentences):
            words = sent.lower().split()
            if len(words) < 10:
                continue
            unique_ratio = len(set(words)) / len(words) if words else 1.0
            if unique_ratio < 0.45 or len(words) > 100 or len([w for w in words if len(w) > 40]) >= 2:
                line_clean_end = i
                break
                
        if line_clean_end < len(sentences):
            truncated = " ".join(sentences[:line_clean_end]).strip()
            if truncated and truncated[-1] not in '.!?':
                truncated += '.'
            if truncated:
                clean_lines.append(truncated)
            break
        else:
            clean_lines.append(line)
            
    return '\n'.join(clean_lines)

def _fix_spacing(text: str) -> str:
    """Remove concatenated word blocks (50+ char pure alpha = garbage)."""
    lines = text.split('\n')
    fixed_lines = []
    for line in lines:
        words = line.split(' ')
        fixed_words = []
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 50 and clean_word.isalpha():
                continue
            fixed_words.append(word)
        fixed_lines.append(' '.join(fixed_words))
    return '\n'.join(fixed_lines)


def generate_section_content(overall_topic: str, section_title: str, section_desc: str, 
                              context_docs: list[Document], project_data: str, format_hint: str = "paragraph") -> tuple[str, list[dict]]:
    """
    Content Generation Module with Citation Grounding.
    
    When context_docs are available (from retriever), the model is instructed to cite them
    using [1], [2] markers. These markers are preserved in cleanup and mapped to real sources.
    When no context_docs exist, the model generates without citations.
    """
    llm = get_llm()
    
    # Format context from retrieved documents
    context_str = ""
    citations_map = []
    valid_markers = set()
    has_evidence = len(context_docs) > 0
    
    for i, doc in enumerate(context_docs):
        marker = f"[{i+1}]"
        source = doc.metadata.get('source', 'Unknown Source')
        title = doc.metadata.get('title', source)
        text = doc.page_content[:600].replace('\n', ' ')
        context_str += f"{marker} Source: {title}\nText: {text}\n\n"
        valid_markers.add(marker)
        
        citations_map.append({
            "marker": marker,
            "source": source,
            "title": title,
            "snippet": text[:200]
        })
        
    if not has_evidence:
        context_str = "No supporting evidence available."
        
    # Safeguard prompt length
    project_data_trunc = project_data[:2000] if project_data else "No project documents uploaded."
    
    # Select appropriate system prompt (with or without citation instructions)
    system_msg = SYSTEM_MSG_WITH_CITATIONS if has_evidence else SYSTEM_MSG_NO_CITATIONS
    
    # Build prompt using the correct chat template
    user_msg = _build_user_msg(
        overall_topic, section_title, section_desc, 
        project_data_trunc, context_str, has_evidence, format_hint
    )
    prompt = format_chat_prompt(system_msg, user_msg)
    
    # Call LLM
    res = llm.invoke(prompt)
    res_text = res if isinstance(res, str) else res.content
    
    # Clean output — pass valid_markers so real citations are preserved
    content = _clean_output(res_text, valid_markers if has_evidence else None)
    
    # Safety: if content is too short after cleaning
    if len(content.strip()) < 50:
        content = (
            f"This section addresses {section_desc.lower()}. "
            f"The detailed implementation and analysis are documented in the project source code "
            f"and supplementary materials provided alongside this report."
        )
    
    return content, citations_map
