"""Hierarchical Academic Report Planner supporting multiple document templates."""

from __future__ import annotations

from typing import Any

TEMPLATES: dict[str, dict[str, Any]] = {
    "academic_project": {
        "label": "University Project Report (13 Sections)",
        "research_sections": {
            "Introduction",
            "Motivation",
            "Literature Survey",
            "Problem Definition",
            "Proposed System",
            "Results & Discussion",
            "Conclusion",
            "Future Scope",
        },
        "sections": [
            {
                "section_id": 1,
                "title": "Introduction",
                "description": "Introduce the problem domain, provide academic background context, and state the purpose of the project.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 2,
                "title": "Motivation",
                "description": "Explain why this problem matters, what gaps exist in current approaches, and what motivated this work.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 3,
                "title": "Literature Survey",
                "description": "Critically review existing research, papers, and systems related to this problem. Compare methodologies and highlight limitations.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 4,
                "title": "Problem Definition",
                "description": "Formally define the problem being addressed, including inputs, expected outputs, assumptions, and constraints.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 5,
                "title": "Objectives",
                "description": "List the specific, measurable technical and academic objectives this project aims to achieve.",
                "format": "bullets",
                "subsections": [],
            },
            {
                "section_id": 6,
                "title": "Requirement Analysis (SRS)",
                "description": "Document the Software Requirement Specification including functional, non-functional, hardware/software requirements, and use cases.",
                "subsections": [
                    {
                        "title": "Functional Requirements",
                        "description": "List all core functional capabilities the system must fulfill.",
                        "format": "bullets",
                    },
                    {
                        "title": "Non-Functional Requirements",
                        "description": "Specify performance, reliability, scalability, security, and usability requirements.",
                        "format": "bullets",
                    },
                    {
                        "title": "Hardware & Software Requirements",
                        "description": "Detail the hardware and software stack required for development and deployment.",
                        "format": "bullets_table",
                    },
                    {
                        "title": "Use Cases",
                        "description": "Describe key user interaction scenarios with actors, preconditions, and workflows.",
                        "format": "bullets",
                    },
                ],
            },
            {
                "section_id": 7,
                "title": "Proposed System",
                "description": "Describe the proposed architecture, its technical advantages over existing solutions, and project scope.",
                "subsections": [
                    {
                        "title": "Description of Proposed System",
                        "description": "Provide a detailed explanation of the proposed system and its end-to-end operation.",
                        "format": "bullets",
                    },
                    {
                        "title": "Advantages & Applications",
                        "description": "Highlight the key technical advantages and real-world applications of the proposed approach.",
                        "format": "bullets",
                    },
                    {
                        "title": "Scope",
                        "description": "Define the operational boundaries, assumptions, and scope of the system.",
                        "format": "bullets",
                    },
                ],
            },
            {
                "section_id": 8,
                "title": "System Architecture & Design",
                "description": "Present the layered system architecture, data flow, and inter-module interfaces.",
                "subsections": [
                    {
                        "title": "Architecture Diagram",
                        "description": "Explain the high-level components and layering depicted in the system architecture diagram.",
                        "format": "paragraph",
                    },
                    {
                        "title": "Data Flow",
                        "description": "Trace how data moves through ingestion, indexing, retrieval, generation, and verification.",
                        "format": "paragraph",
                    },
                    {
                        "title": "Module Interaction",
                        "description": "Explain how individual modules communicate, pass typed payloads, and handle retries.",
                        "format": "paragraph",
                    },
                ],
            },
            {
                "section_id": 9,
                "title": "Modules / Implementation",
                "description": "Detail the concrete engineering implementation of each core system module.",
                "subsections": [
                    {
                        "title": "Module 1: Data Collection / Preprocessing",
                        "description": "Describe document parsing, OCR, vision analysis, and chunking pipelines.",
                        "format": "paragraph",
                    },
                    {
                        "title": "Module 2: Core Processing / Modeling",
                        "description": "Describe the hybrid retrieval, modeling, generation, and verification logic.",
                        "format": "paragraph",
                    },
                    {
                        "title": "Module 3: Output / Visualization",
                        "description": "Describe report aggregation, citation normalization, diagram generation, and export formats.",
                        "format": "paragraph",
                    },
                    {
                        "title": "Implementation Details",
                        "description": "Discuss the core algorithms, libraries, and engineering trade-offs used.",
                        "format": "paragraph",
                    },
                ],
            },
            {
                "section_id": 10,
                "title": "Testing",
                "description": "Describe the automated testing strategy and evaluation methodology.",
                "subsections": [
                    {
                        "title": "Unit Testing",
                        "description": "Describe unit tests validating individual components and edge cases.",
                        "format": "bullets",
                    },
                    {
                        "title": "Integration Testing",
                        "description": "Describe integration tests validating end-to-end pipeline behavior.",
                        "format": "bullets",
                    },
                    {
                        "title": "Evaluation Strategy",
                        "description": "Specify quantitative evaluation metrics, benchmarks, and acceptance thresholds.",
                        "format": "bullets_table",
                    },
                ],
            },
            {
                "section_id": 11,
                "title": "Results & Discussion",
                "description": "Present quantitative results, performance metrics, NLI verification outcomes, and analytical discussion.",
                "format": "table",
                "subsections": [],
            },
            {
                "section_id": 12,
                "title": "Conclusion",
                "description": "Summarize the project contributions, verified findings, and overall impact.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 13,
                "title": "Future Scope",
                "description": "Discuss concrete extensions, scalability enhancements, and future research directions.",
                "format": "bullets",
                "subsections": [],
            },
        ],
    },
    "ieee_paper": {
        "label": "IEEE Research Paper (7 Sections)",
        "research_sections": {
            "Abstract",
            "Introduction",
            "Related Work",
            "Methodology",
            "Experimental Setup & Results",
            "Discussion & Limitations",
            "Conclusion & Future Work",
        },
        "sections": [
            {
                "section_id": 1,
                "title": "Abstract",
                "description": "Concise 1-paragraph academic abstract summarizing problem, method, key results, and significance.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 2,
                "title": "Introduction",
                "description": "Motivate the research problem, identify literature gaps, and enumerate paper contributions.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 3,
                "title": "Related Work",
                "description": "Synthesize prior work, contrast paradigms, and position this approach relative to state of the art.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 4,
                "title": "Methodology",
                "description": "Formalize the proposed framework, architecture components, algorithms, and design choices.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 5,
                "title": "Experimental Setup & Results",
                "description": "Detail datasets, evaluation metrics, baselines, and summarize quantitative findings in a table.",
                "format": "table",
                "subsections": [],
            },
            {
                "section_id": 6,
                "title": "Discussion & Limitations",
                "description": "Analyze ablation findings, failure modes, computational trade-offs, and validity threats.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 7,
                "title": "Conclusion & Future Work",
                "description": "Conclude with key takeaways and actionable next research directions.",
                "format": "paragraph",
                "subsections": [],
            },
        ],
    },
    "technical_survey": {
        "label": "Technical Literature Survey (6 Sections)",
        "research_sections": {
            "Executive Summary",
            "Background & Taxonomy",
            "Comparative Analysis of Methods",
            "Datasets & Benchmarks",
            "Open Challenges",
            "Conclusion",
        },
        "sections": [
            {
                "section_id": 1,
                "title": "Executive Summary",
                "description": "Provide a concise synthesis of the survey scope, core themes, and headline findings.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 2,
                "title": "Background & Taxonomy",
                "description": "Establish foundational definitions and categorize existing approaches into a clear taxonomy.",
                "format": "paragraph",
                "subsections": [],
            },
            {
                "section_id": 3,
                "title": "Comparative Analysis of Methods",
                "description": "Compare major techniques across strengths, weaknesses, complexity, and suitability.",
                "format": "table",
                "subsections": [],
            },
            {
                "section_id": 4,
                "title": "Datasets & Benchmarks",
                "description": "Review standard benchmarks, evaluation metrics, and reproducibility practices in this area.",
                "format": "bullets_table",
                "subsections": [],
            },
            {
                "section_id": 5,
                "title": "Open Challenges",
                "description": "Identify unsolved bottlenecks, scaling limits, and reliability concerns.",
                "format": "bullets",
                "subsections": [],
            },
            {
                "section_id": 6,
                "title": "Conclusion",
                "description": "Summarize the state of the field and emerging research trajectories.",
                "format": "paragraph",
                "subsections": [],
            },
        ],
    },
}


def list_templates() -> list[dict[str, Any]]:
    """Return available templates with labels and section titles."""
    return [
        {
            "id": key,
            "label": tpl["label"],
            "sections": [s["title"] for s in tpl["sections"]],
        }
        for key, tpl in TEMPLATES.items()
    ]


def generate_plan(
    topic: str,
    template: str = "academic_project",
    selected_sections: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a structured hierarchical outline for the given topic and template."""
    tpl = TEMPLATES.get(template, TEMPLATES["academic_project"])
    sections = list(tpl["sections"])

    if selected_sections:
        allowed = {s.strip().lower() for s in selected_sections}
        filtered = [s for s in sections if s["title"].lower() in allowed]
        if filtered:
            sections = [
                {**sec, "section_id": idx + 1} for idx, sec in enumerate(filtered)
            ]

    return {
        "title": topic,
        "template": template if template in TEMPLATES else "academic_project",
        "research_sections": set(tpl["research_sections"]),
        "sections": sections,
    }
