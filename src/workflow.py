from src.input_processor import MultimodalProcessor
from src.planner import generate_plan
from src.retriever import generate_queries, retrieve, initialize_kb
from src.generator import generate_section_content
from src.evaluator import evaluator
from src.diagram_generator import DiagramGenerator
from src.config import config

# Sections that require academic retrieval + NLI verification
RESEARCH_SECTIONS = {
    "Introduction", "Motivation", "Literature Survey", "Problem Definition",
    "Proposed System", "Results & Discussion", "Conclusion", "Future Scope"
}

# Sections that are project-specific (no external retrieval needed)
PROJECT_SECTIONS = {
    "Objectives", "Requirement Analysis (SRS)", "System Architecture & Design",
    "Modules / Implementation", "Testing"
}

class ReportWorkflow:
    def __init__(self, topic: str, uploaded_files: list = None, status_callback=None):
        self.topic = topic
        self.uploaded_files = uploaded_files or []
        self.status_callback = status_callback
        self.plan = None
        self.final_report = ""
        self.all_citations = []
        self.aggregated_sections = []
        self.diagram_map = {}
        self.vectorstore = None
        self.graph_kb = None
        
    def _log(self, msg: str):
        print(msg)
        if self.status_callback:
            self.status_callback(msg)
            
    def _generate_subsection(self, section_title, sub_title, sub_desc, project_data, use_retrieval=False, format_hint="paragraph"):
        """Generate content for a single subsection."""
        full_title = f"{section_title} - {sub_title}"
        self._log(f"  -> Subsection: {sub_title}")
        
        if use_retrieval:
            queries = generate_queries(sub_title, sub_desc, project_data)
            self._log(f"     Queries: {queries}")
            context_docs = retrieve(queries, vectorstore=self.vectorstore, graph_kb=self.graph_kb)
            self._log(f"     Retrieved {len(context_docs)} sources.")
        else:
            context_docs = []
            
        content, citations = generate_section_content(
            self.topic, full_title, sub_desc, context_docs, project_data, format_hint=format_hint
        )
        
        # Evaluate confidence for all subsections
        conf_score = evaluator.evaluate(content, context_docs, citations)
        self._log(f"     Confidence: {conf_score:.2f}")
        
        return content, citations
    
    def _process_section_with_retrieval(self, section_title, section_desc, project_data, format_hint="paragraph"):
        """Process a section that needs external retrieval + NLI evaluation + reflection."""
        queries = generate_queries(section_title, section_desc, project_data)
        self._log(f"Generated Queries: {queries}")
        
        attempt = 0
        final_content = ""
        final_citations = []
        
        while attempt < config.MAX_RETRIES:
            self._log(f"Attempt {attempt+1}: Retrieving and Reranking context...")
            context_docs = retrieve(queries, vectorstore=self.vectorstore, graph_kb=self.graph_kb)
            self._log(f"Retrieved {len(context_docs)} sources after reranking.")
            
            self._log("Generating section content...")
            content, citations_map = generate_section_content(
                self.topic, section_title, section_desc, context_docs, project_data, format_hint=format_hint
            )
            
            self._log("Evaluating confidence (NLI)...")
            conf_score = evaluator.evaluate(content, context_docs, citations_map)
            self._log(f"Confidence Score: {conf_score:.2f}")
            
            if conf_score >= config.CONFIDENCE_THRESHOLD:
                final_content = content
                final_citations = citations_map
                self._log("High confidence achieved. Moving to aggregation.")
                break
            else:
                self._log(f"Confidence {conf_score:.2f} < threshold. Triggering Reflection...")
                attempt += 1
                if attempt < config.MAX_RETRIES:
                    self._log("Reflection Module: Refining queries...")
                    new_q = [
                        f"{section_title} detailed analysis survey",
                        f"{section_title} {self.topic} recent advances"
                    ]
                    queries.extend(new_q)
                    queries = list(set(queries))
                else:
                    self._log("Max retries reached. Accepting best available content.")
                    final_content = content
                    final_citations = citations_map
                    
        return final_content, final_citations
    
    def _process_section_project_only(self, section_title, section_desc, project_data, format_hint="paragraph"):
        """Process a section that relies only on project data (no external retrieval)."""
        self._log("Generating from project data (no external retrieval needed)...")
        content, citations_map = generate_section_content(
            self.topic, section_title, section_desc, [], project_data, format_hint=format_hint
        )
        
        # Evaluate structural confidence even without retrieval
        self._log("Evaluating confidence (NLI)...")
        conf_score = evaluator.evaluate(content, [], citations_map)
        self._log(f"Confidence Score: {conf_score:.2f}")
        
        return content, citations_map
            
    def run(self):
        # 1. Multimodal Input Processing Layer
        self._log("Processing Multimodal Inputs (Text & Images)...")
        documents, project_data = MultimodalProcessor.process_files(self.uploaded_files, self.topic)
        
        # 1.5 Live Web Grounding (Perplexity-Style)
        self._log("Fetching Live Academic Web Context...")
        live_docs = MultimodalProcessor.fetch_live_web_context(self.topic)
        documents.extend(live_docs)
        
        self._log("Initializing Knowledge Base with BGE Embeddings...")
        vs, gkb = initialize_kb(documents)
        if vs is not None:
            self.vectorstore = vs
            self.graph_kb = gkb
            self._log(f"Knowledge Base initialized with {len(documents)} document chunks.")
        else:
            self._log("No valid documents or web sources to index. Relying strictly on fallback logic.")
            
        # 2. Predefined Structure Planner
        self._log(f"Generating predefined structure for topic: '{self.topic}'...")
        self.plan = generate_plan(self.topic)
        total_sections = len(self.plan.get("sections", []))
        self._log(f"Plan generated: {total_sections} main sections.")
        
        # 3. Section-wise Processing
        for section in self.plan.get("sections", []):
            section_title = section.get("title", "")
            section_desc = section.get("description", "")
            subsections = section.get("subsections", [])
            
            self._log(f"\n{'='*50}")
            self._log(f"--- Processing Section {section['section_id']}: {section_title} ---")
            
            needs_retrieval = section_title in RESEARCH_SECTIONS
            
            if subsections:
                combined_content = ""
                combined_citations = []
                
                for sub in subsections:
                    sub_content, sub_citations = self._generate_subsection(
                        section_title, sub["title"], sub["description"],
                        project_data, use_retrieval=needs_retrieval,
                        format_hint=sub.get("format", "paragraph")
                    )
                    combined_content += f"### {sub['title']}\n\n{sub_content}\n\n"
                    combined_citations.extend(sub_citations)
                    
                self.aggregated_sections.append({
                    "title": section_title,
                    "content": combined_content,
                    "citations": combined_citations
                })
                self.all_citations.extend(combined_citations)
            else:
                format_hint = section.get("format", "paragraph")
                if needs_retrieval:
                    content, citations = self._process_section_with_retrieval(
                        section_title, section_desc, project_data, format_hint=format_hint
                    )
                else:
                    content, citations = self._process_section_project_only(
                        section_title, section_desc, project_data, format_hint=format_hint
                    )
                    
                self.aggregated_sections.append({
                    "title": section_title,
                    "content": content,
                    "citations": citations
                })
                self.all_citations.extend(citations)
            
            self._log(f"Section '{section_title}' complete.")
        
        # 4. Diagram Generation
        self._log(f"\n{'='*50}")
        self._log("Generating academic diagrams...")
        try:
            diag_gen = DiagramGenerator(self.topic)
            self.diagram_map = diag_gen.generate_all()
            total_diags = sum(len(v) for v in self.diagram_map.values())
            self._log(f"Generated {total_diags} diagrams for {len(self.diagram_map)} sections.")
        except Exception as e:
            self._log(f"Diagram generation failed (non-fatal): {e}")
            self.diagram_map = {}

        # 5. Aggregation Module with Global Citation Numbering
        self._log(f"\n{'='*50}")
        self._log("Aggregation Module: Assembling Final Structured Report...")
        
        global_citations = {}
        global_ref_list = []
        
        self.final_report += f"# {self.plan.get('title', self.topic)}\n\n"
        
        # Build TOC
        self.final_report += "## Table of Contents\n\n"
        for i, sec in enumerate(self.aggregated_sections):
            self.final_report += f"- [{i+1}. {sec['title']}](#{i+1}-{sec['title'].lower().replace(' ', '-')})\n"
        self.final_report += "\n"
        
        # Build List of Figures
        fig_count = sum(len(v) for v in self.diagram_map.values())
        if fig_count > 0:
            self.final_report += "## List of Figures\n\n"
            fig_idx = 1
            for i, sec in enumerate(self.aggregated_sections):
                if sec['title'] in self.diagram_map:
                    for _ in self.diagram_map[sec['title']]:
                        self.final_report += f"- Figure {fig_idx}: Diagram in Section {i+1}. {sec['title']}\n"
                        fig_idx += 1
            self.final_report += "\n"
            
        # Build List of Tables
        # Simple heuristic: any section that requested 'table' format is assumed to have a table
        table_sections = []
        for section in self.plan.get("sections", []):
            if "table" in section.get("format", ""):
                table_sections.append(section["title"])
            for sub in section.get("subsections", []):
                if "table" in sub.get("format", ""):
                    table_sections.append(f"{section['title']} - {sub['title']}")
        
        if table_sections:
            self.final_report += "## List of Tables\n\n"
            for i, title in enumerate(table_sections):
                self.final_report += f"- Table {i+1}: Table in {title}\n"
            self.final_report += "\n"
        
        for i, sec in enumerate(self.aggregated_sections):
            section_num = i + 1
            content = sec['content']
            section_citations = sec.get('citations', [])
            
            for cite in section_citations:
                source = cite.get('source', '')
                local_marker = cite.get('marker', '')
                title = cite.get('title', source)
                
                if source and source not in global_citations:
                    global_num = len(global_ref_list) + 1
                    global_citations[source] = global_num
                    global_ref_list.append({
                        'number': global_num,
                        'source': source,
                        'title': title,
                        'snippet': cite.get('snippet', '')
                    })
                
                if source and local_marker:
                    global_num = global_citations[source]
                    content = content.replace(local_marker, f"[{global_num}]")
            
            self.final_report += f"## {section_num}. {sec['title']}\n\n"
            self.final_report += f"{content}\n\n"
        
        if global_ref_list:
            self.final_report += "## References\n\n"
            for ref in global_ref_list:
                source_display = ref['title'] if ref['title'] != ref['source'] else ref['source']
                self.final_report += f"**[{ref['number']}]** {source_display} - *{ref['source']}*\n\n"
            self._log(f"References section added with {len(global_ref_list)} unique sources.")
        else:
            self._log("No citations available. Upload documents or enable web search.")
             
        self._log("Report generation entirely complete.")
        return self.final_report, self.all_citations, self.diagram_map
