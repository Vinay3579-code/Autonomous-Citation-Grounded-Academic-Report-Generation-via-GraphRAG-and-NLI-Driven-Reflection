def generate_plan(topic: str) -> dict:
    """
    Predefined Structure Planner Module.
    Generates a complete 13-section academic project report structure.
    Format hints: 'bullets', 'table', 'bullets_table', or 'paragraph' (default).
    """
    plan = {
        "title": topic,
        "sections": [
            {
                "section_id": 1,
                "title": "Introduction",
                "description": "Introduce the problem domain, give background context, and state the purpose of the project.",
                "format": "paragraph",
                "subsections": []
            },
            {
                "section_id": 2,
                "title": "Motivation",
                "description": "Explain why this problem is worth solving, what gaps exist, and what inspired this work.",
                "format": "paragraph",
                "subsections": []
            },
            {
                "section_id": 3,
                "title": "Literature Survey",
                "description": "Review existing research, papers, and systems related to this problem. Compare approaches and identify limitations.",
                "format": "paragraph",
                "subsections": []
            },
            {
                "section_id": 4,
                "title": "Problem Definition",
                "description": "Formally define the problem being addressed. State the input, output, and constraints.",
                "format": "paragraph",
                "subsections": []
            },
            {
                "section_id": 5,
                "title": "Objectives",
                "description": "List the specific, measurable objectives this project aims to achieve.",
                "format": "bullets",
                "subsections": []
            },
            {
                "section_id": 6,
                "title": "Requirement Analysis (SRS)",
                "description": "Document the Software Requirement Specification including functional, non-functional, hardware/software requirements and use cases.",
                "subsections": [
                    {"title": "Functional Requirements", "description": "List all functional requirements the system must fulfill.", "format": "bullets"},
                    {"title": "Non-Functional Requirements", "description": "List performance, scalability, reliability, and usability requirements.", "format": "bullets"},
                    {"title": "Hardware & Software Requirements", "description": "List the hardware and software needed for development and deployment of the system.", "format": "bullets_table"},
                    {"title": "Use Cases", "description": "Describe key use case scenarios with actors, preconditions, and workflows.", "format": "bullets"}
                ]
            },
            {
                "section_id": 7,
                "title": "Proposed System",
                "description": "Describe the proposed system, its advantages over existing solutions, and scope.",
                "subsections": [
                    {"title": "Description of Proposed System", "description": "Provide a detailed description of the proposed system and how it works.", "format": "bullets"},
                    {"title": "Advantages & Applications", "description": "Highlight the key advantages and real-world applications of the proposed approach.", "format": "bullets"},
                    {"title": "Scope", "description": "Define the boundaries, limitations, and scope of the project.", "format": "bullets"}
                ]
            },
            {
                "section_id": 8,
                "title": "System Architecture & Design",
                "description": "Present the system architecture, data flow, and module interactions.",
                "subsections": [
                    {"title": "Architecture Diagram", "description": "Describe and reference the system architecture diagram.", "format": "paragraph"},
                    {"title": "Data Flow", "description": "Explain how data flows through the system from input to output.", "format": "paragraph"},
                    {"title": "Module Interaction", "description": "Describe how individual modules communicate and interact.", "format": "paragraph"}
                ]
            },
            {
                "section_id": 9,
                "title": "Modules / Implementation",
                "description": "Detail the implementation of each module in the system.",
        "subsections": [
            {"title": "Module 1: Data Collection / Preprocessing", "description": "Describe the first major phase or module of the proposed methodology.", "format": "paragraph"},
            {"title": "Module 2: Core Processing / Modeling", "description": "Describe the central processing, modeling, or analytical module.", "format": "paragraph"},
            {"title": "Module 3: Output / Visualization", "description": "Describe how the final results are generated or presented.", "format": "paragraph"},
            {"title": "Implementation Details", "description": "Discuss the algorithms, frameworks, or specific techniques used to implement these modules.", "format": "paragraph"}
        ]
            },
            {
                "section_id": 10,
                "title": "Testing",
                "description": "Describe the testing strategy and evaluation methods used.",
                "subsections": [
                    {"title": "Unit Testing", "description": "Describe unit tests for individual modules.", "format": "bullets"},
                    {"title": "Integration Testing", "description": "Describe integration tests for the end-to-end pipeline.", "format": "bullets"},
                    {"title": "Evaluation Strategy", "description": "Describe the evaluation metrics and benchmarks used.", "format": "bullets_table"}
                ]
            },
            {
                "section_id": 11,
                "title": "Results & Discussion",
                "description": "Present experimental results, performance metrics, confidence scores, and discuss findings.",
                "format": "table",
                "subsections": []
            },
            {
                "section_id": 12,
                "title": "Conclusion",
                "description": "Summarize the project, its contributions, and key takeaways.",
                "format": "paragraph",
                "subsections": []
            },
            {
                "section_id": 13,
                "title": "Future Scope",
                "description": "Discuss potential improvements, extensions, and future research directions.",
                "format": "bullets",
                "subsections": []
            }
        ]
    }
    return plan
