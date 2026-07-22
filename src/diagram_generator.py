import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os
import tempfile
import json
import re
from src.llm_factory import get_llm, format_chat_prompt

class DiagramGenerator:
    """Generates professional academic diagrams using matplotlib."""

    def __init__(self, topic, output_dir=None):
        self.topic = topic
        self.output_dir = output_dir or tempfile.mkdtemp(prefix='report_diagrams_')
        os.makedirs(self.output_dir, exist_ok=True)
        # Colors
        self.BG = '#FAFAFA'

    def _fig(self, w=12, h=7):
        fig, ax = plt.subplots(figsize=(w, h))
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.axis('off')
        fig.patch.set_facecolor(self.BG)
        ax.set_facecolor(self.BG)
        return fig, ax

    def _box(self, ax, cx, cy, w, h, text, color, fs=9):
        b = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                           boxstyle="round,pad=0.12", facecolor=color,
                           edgecolor='#B0BEC5', linewidth=1.5)
        ax.add_patch(b)
        ax.text(cx, cy, text, ha='center', va='center',
                fontsize=fs, color='white', fontweight='bold')

    def _arr(self, ax, x1, y1, x2, y2, color='#546E7A', lw=2, dash=False):
        style = 'dashed' if dash else 'solid'
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw, linestyle=style))

    def _txt(self, ax, x, y, text, fs=8, color='#212121', ha='center', style='normal'):
        ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va='center', style=style)

    def _band(self, ax, y, h, color, label, w=13.4):
        r = plt.Rectangle((0.3, y), w, h, facecolor=color,
                           edgecolor='#E0E0E0', linewidth=0.8, alpha=0.4, zorder=0)
        ax.add_patch(r)
        self._txt(ax, 13.3, y + h/2, label, fs=7, color='#78909C', style='italic', ha='right')

    def _save(self, fig, name):
        p = os.path.join(self.output_dir, f'{name}.png')
        fig.savefig(p, dpi=150, bbox_inches='tight', facecolor=self.BG, pad_inches=0.3)
        plt.close(fig)
        return p

    def _get_dynamic_labels(self, diagram_type, default_labels):
        """Fetches dynamic labels from the LLM based on the topic. Falls back to defaults if it fails."""
        try:
            llm = get_llm()
            if not llm: return default_labels
            
            system_msg = "You are an expert system architect. Output ONLY a valid JSON list of strings representing very short, 2-4 word labels for a diagram."
            
            if diagram_type == 'use_case':
                user_msg = f"Provide exactly 9 short labels for a Use Case diagram about: '{self.topic}'. Format: [\"Actor 1\", \"Actor 2\", \"Use Case 1\", \"Use Case 2\", \"Use Case 3\", \"Use Case 4\", \"Use Case 5\", \"Use Case 6\", \"Use Case 7\"]."
            elif diagram_type == 'pipeline':
                user_msg = f"Provide exactly 8 short sequential steps for a process pipeline about: '{self.topic}'. Format: [\"Step 1\", \"Step 2\", \"Step 3\", \"Step 4\", \"Step 5\", \"Step 6\", \"Step 7\", \"Step 8\"]."
            elif diagram_type == 'data_flow':
                user_msg = f"Provide exactly 9 short stages for a data flow diagram about: '{self.topic}'. Format: [\"Stage 1\", \"Stage 2\", \"Stage 3\", \"Stage 4\", \"Stage 5\", \"Stage 6\", \"Stage 7\", \"Stage 8\", \"Stage 9\"]."
            elif diagram_type == 'architecture':
                user_msg = f"Provide exactly 11 short system components for an architecture about: '{self.topic}'. Format: [\"Input 1\", \"Input 2\", \"Input 3\", \"Process 1\", \"Process 2\", \"Process 3\", \"Layer 3A\", \"Layer 3B\", \"Layer 3C\", \"Output 1\", \"Output 2\"]."
            elif diagram_type == 'testing':
                user_msg = f"Provide exactly 10 short testing/evaluation metrics for a system about: '{self.topic}'. Format: [\"Unit 1\", \"Unit 2\", \"Unit 3\", \"Unit 4\", \"Integ 1\", \"Integ 2\", \"Integ 3\", \"Eval 1\", \"Eval 2\", \"Eval 3\"]."
            else:
                return default_labels
                
            prompt = format_chat_prompt(system_msg, user_msg)
            response = llm(prompt)
            
            # Extract JSON list
            match = re.search(r'\[(.*?)\]', response, re.DOTALL)
            if match:
                labels = json.loads('[' + match.group(1) + ']')
                if len(labels) == len(default_labels):
                    # Clean up long text, add a newline near the middle space for box formatting
                    clean_labels = []
                    for l in labels:
                        s = str(l).strip()[:30]
                        if ' ' in s and '\n' not in s:
                            mid = len(s) // 2
                            spaces = [m.start() for m in re.finditer(' ', s)]
                            if spaces:
                                closest_space = min(spaces, key=lambda x: abs(x - mid))
                                s = s[:closest_space] + '\n' + s[closest_space+1:]
                        clean_labels.append(s)
                    return clean_labels
        except Exception as e:
            print(f"Failed to generate dynamic labels for {diagram_type}: {e}")
            
        return default_labels

    # Diagram 1: System Architecture
    def generate_system_architecture(self):
        fig, ax = self._fig(14, 9)
        self._txt(ax, 7, 8.6, 'System Architecture', fs=16, color='#212121')
        self._txt(ax, 7, 8.2, self.topic, fs=9, color='#78909C', style='italic')

        labels = self._get_dynamic_labels('architecture', [
            'User Input\n(Topic + Files)', 'Multimodal\nProcessor', 'Structure\nPlanner',
            'Query\nGenerator', 'FAISS + BGE\nRetriever', 'CrossEncoder\nReranker',
            'LLM Generator\n(Qwen 7B)', 'NLI Evaluator\n(DeBERTa)', 'Reflection\nModule',
            'Aggregation Module', 'Report Output\n(Markdown / DOCX)'
        ])

        self._band(ax, 6.2, 1.5, '#E3F2FD', 'Input Layer')
        self._band(ax, 4.2, 1.5, '#E8F5E9', 'Retrieval Layer')
        self._band(ax, 2.2, 1.5, '#FFF3E0', 'Processing Layer')
        self._band(ax, 0.3, 1.5, '#FFEBEE', 'Output Layer')

        # Input
        self._box(ax, 2.5, 6.95, 2.8, 0.9, labels[0], '#1565C0')
        self._box(ax, 6, 6.95, 2.8, 0.9, labels[1], '#1E88E5')
        self._box(ax, 9.5, 6.95, 2.8, 0.9, labels[2], '#1565C0')
        # Retrieval
        self._box(ax, 2.5, 4.95, 2.8, 0.9, labels[3], '#2E7D32')
        self._box(ax, 6, 4.95, 2.8, 0.9, labels[4], '#43A047')
        self._box(ax, 9.5, 4.95, 2.8, 0.9, labels[5], '#2E7D32')
        self._box(ax, 12.5, 4.95, 1.5, 0.9, 'Knowledge\nBase', '#6A1B9A', fs=8)
        # Processing
        self._box(ax, 2.5, 2.95, 2.8, 0.9, labels[6], '#E65100')
        self._box(ax, 6, 2.95, 2.8, 0.9, labels[7], '#F57C00')
        self._box(ax, 9.5, 2.95, 2.8, 0.9, labels[8], '#E65100')
        # Output
        self._box(ax, 4, 1.05, 3.5, 0.9, labels[9], '#C62828')
        self._box(ax, 9.5, 1.05, 3.5, 0.9, labels[10], '#E53935')

        # Arrows
        for x1, y1, x2, y2 in [
            (3.9, 6.95, 4.6, 6.95), (7.4, 6.95, 8.1, 6.95),        # input horiz
            (2.5, 6.5, 2.5, 5.4), (6, 6.5, 6, 5.4), (9.5, 6.5, 9.5, 5.4),  # input->retr
            (3.9, 4.95, 4.6, 4.95), (7.4, 4.95, 8.1, 4.95),        # retr horiz
            (10.9, 4.95, 11.75, 4.95),                               # reranker->kb
            (2.5, 4.5, 2.5, 3.4), (6, 4.5, 6, 3.4),                 # retr->proc
            (3.9, 2.95, 4.6, 2.95), (7.4, 2.95, 8.1, 2.95),        # proc horiz
            (4, 2.5, 4, 1.5), (5.75, 1.05, 7.75, 1.05),             # proc->output
        ]:
            self._arr(ax, x1, y1, x2, y2)
        # Reflection loop
        self._arr(ax, 9.5, 3.4, 3.9, 3.4, color='#6A1B9A', dash=True)
        self._txt(ax, 6.7, 3.6, 'Retry if low confidence', fs=7, color='#6A1B9A', style='italic')

        return self._save(fig, 'system_architecture')

    # Diagram 2: Data Flow
    def generate_data_flow(self):
        fig, ax = self._fig(14, 6)
        self._txt(ax, 7, 5.6, 'Data Flow Diagram', fs=16, color='#212121')
        self._txt(ax, 7, 5.2, self.topic, fs=9, color='#78909C', style='italic')

        labels = self._get_dynamic_labels('data_flow', [
            'User\nInput', 'Document\nParsing', 'Query\nGeneration', 'Retrieval &\nReranking',
            'LLM\nGeneration', 'NLI\nEvaluation', 'Reflection\nLoop', 'Aggregation', 'Final\nReport'
        ])

        nodes = [
            (1.5, 3, labels[0], '#1565C0'),
            (4, 3, labels[1], '#1E88E5'),
            (6.5, 3, labels[2], '#2E7D32'),
            (9, 3, labels[3], '#43A047'),
            (11.5, 3, labels[4], '#E65100'),
            (9, 1, labels[5], '#F57C00'),
            (6.5, 1, labels[6], '#6A1B9A'),
            (4, 1, labels[7], '#C62828'),
            (1.5, 1, labels[8], '#E53935'),
        ]
        for cx, cy, t, c in nodes:
            self._box(ax, cx, cy, 2, 0.9, t, c, fs=9)

        arrows = [
            (2.5, 3, 3, 3), (5, 3, 5.5, 3), (7.5, 3, 8, 3),
            (10, 3, 10.5, 3), (11.5, 2.55, 11.5, 1.9),
            (11.5, 1.55, 11.5, 1.45), (10, 1, 9.5, 1),  # gen->eval
        ]
        for a in arrows:
            self._arr(ax, *a)
        self._arr(ax, 9, 1.45, 9, 1.9)  # dummy fix
        # eval -> reflection or aggregation
        self._arr(ax, 8, 1, 7.5, 1)
        self._arr(ax, 5.5, 1, 5, 1)
        self._arr(ax, 3, 1, 2.5, 1)
        # Reflection back to retrieval
        self._arr(ax, 6.5, 1.45, 6.5, 2.55, color='#6A1B9A', dash=True)
        self._txt(ax, 5.8, 2, 'Low\nconf.', fs=7, color='#6A1B9A', style='italic')
        # Labels on arrows
        self._txt(ax, 3.5, 3.35, 'raw text', fs=7, color='#78909C', style='italic')
        self._txt(ax, 5.9, 3.35, 'queries', fs=7, color='#78909C', style='italic')
        self._txt(ax, 8.5, 3.35, 'docs', fs=7, color='#78909C', style='italic')
        self._txt(ax, 10.5, 3.35, 'context', fs=7, color='#78909C', style='italic')

        return self._save(fig, 'data_flow')

    # Diagram 3: Pipeline Workflow
    def generate_pipeline_workflow(self):
        fig, ax = self._fig(10, 12)
        self._txt(ax, 5, 11.5, 'Process Workflow', fs=16, color='#212121')
        self._txt(ax, 5, 11.1, self.topic, fs=9, color='#78909C', style='italic')

        labels = self._get_dynamic_labels('pipeline', [
            'Receive Topic &\nUpload Documents', 'Parse & Index\nDocuments (FAISS)',
            'Generate 13-Section\nReport Plan', 'Generate Search\nQueries per Section',
            'Retrieve & Rerank\nRelevant Context', 'LLM Generates\nSection Content',
            'NLI Confidence\nEvaluation', 'Aggregate &\nExport Report'
        ])

        steps = [
            (5, 10.5, labels[0], '#1565C0'),
            (5, 9.2, labels[1], '#1E88E5'),
            (5, 7.9, labels[2], '#2E7D32'),
            (5, 6.6, labels[3], '#43A047'),
            (5, 5.3, labels[4], '#388E3C'),
            (5, 4.0, labels[5], '#E65100'),
            (5, 2.7, labels[6], '#F57C00'),
            (5, 1.0, labels[7], '#C62828'),
        ]
        for cx, cy, t, c in steps:
            self._box(ax, cx, cy, 3.5, 0.8, t, c, fs=10)

        for i in range(len(steps) - 1):
            y1 = steps[i][1] - 0.4
            y2 = steps[i+1][1] + 0.4
            self._arr(ax, 5, y1, 5, y2)

        # Decision diamond at NLI step
        self._txt(ax, 8, 2.7, 'Confidence\n>= threshold?', fs=9, color='#E65100')
        self._arr(ax, 6.75, 2.7, 7.3, 2.7, color='#E65100')
        # Yes arrow down
        self._txt(ax, 8, 2.0, 'YES', fs=9, color='#2E7D32')
        self._arr(ax, 8, 2.2, 8, 1.6, color='#2E7D32')
        self._arr(ax, 8, 1.6, 6.75, 1.0, color='#2E7D32')
        # No arrow back up
        self._txt(ax, 9.2, 4.0, 'NO\n(Reflect &\n Retry)', fs=8, color='#C62828')
        self._arr(ax, 8.5, 3.0, 9, 4.0, color='#C62828', dash=True)
        self._arr(ax, 9, 4.0, 6.75, 5.3, color='#C62828', dash=True)

        return self._save(fig, 'pipeline_workflow')

    # Diagram 4: Use Case
    def generate_use_case(self):
        fig, ax = self._fig(12, 7)
        self._txt(ax, 6, 6.6, 'Use Case Diagram', fs=16, color='#212121')
        self._txt(ax, 6, 6.2, self.topic, fs=9, color='#78909C', style='italic')

        labels = self._get_dynamic_labels('use_case', [
            'Primary\nUser', 'Secondary\nUser',
            'Action 1', 'Action 2', 'Action 3', 'Action 4', 'Action 5', 'Action 6', 'Action 7'
        ])

        # System boundary
        r = plt.Rectangle((3, 0.5), 6, 5.5, facecolor='#E8EAF6',
                           edgecolor='#3F51B5', linewidth=2, linestyle='--', alpha=0.3)
        ax.add_patch(r)
        
        system_name = self.topic if len(self.topic) < 40 else self.topic[:37] + '...'
        self._txt(ax, 6, 5.7, system_name, fs=10, color='#3F51B5')

        # Actors
        for ay, label in [(4.5, labels[0]), (2.5, labels[1])]:
            self._box(ax, 1.2, ay, 2, 0.8, label, '#37474F', fs=9)

        # Use cases
        cases = [
            (5, 5, labels[2]),
            (5, 4, labels[3]),
            (5, 3, labels[4]),
            (5, 2, labels[5]),
            (5, 1, labels[6]),
            (8, 4, labels[7]),
            (8, 2.5, labels[8]),
        ]
        for cx, cy, t in cases:
            self._box(ax, cx, cy, 2.2, 0.7, t, '#3F51B5', fs=8)

        # Actor connections
        for ay, targets in [(4.5, [5, 4, 3, 2, 1]), (2.5, [3, 2])]:
            for t in targets:
                self._arr(ax, 2.2, ay, 3.9, t, color='#78909C', lw=1)

        self._arr(ax, 2.2, 2.5, 6.9, 4, color='#78909C', lw=1)
        self._arr(ax, 2.2, 2.5, 6.9, 2.5, color='#78909C', lw=1)

        return self._save(fig, 'use_case')

    # Diagram 5: Testing Strategy
    def generate_testing_strategy(self):
        fig, ax = self._fig(12, 6)
        self._txt(ax, 6, 5.5, 'Testing & Evaluation Strategy', fs=16, color='#212121')
        self._txt(ax, 6, 5.1, self.topic, fs=9, color='#78909C', style='italic')

        labels = self._get_dynamic_labels('testing', [
            'Phase 1', 'Phase 2', 'Phase 3', 'Phase 4',
            'Phase 5', 'Phase 6', 'Phase 7',
            'Phase 8', 'Phase 9', 'Phase 10'
        ])

        levels = [
            (2, 3, 'Component Testing', '#1565C0',
             [labels[0], labels[1], labels[2], labels[3]]),
            (6, 3, 'System\nTesting', '#2E7D32',
             [labels[4], labels[5], labels[6]]),
            (10, 3, 'Evaluation\nMetrics', '#E65100',
             [labels[7], labels[8], labels[9]]),
        ]
        for cx, cy, title, color, items in levels:
            self._box(ax, cx, cy + 1.2, 3, 0.8, title, color, fs=11)
            for i, item in enumerate(items):
                ix = cx - 1.2 + i * 1.2 if len(items) == 3 else cx - 1.8 + i * 1.2
                self._box(ax, ix, cy - 0.3, 1.1, 0.7, item, color + 'BB', fs=7)
                self._arr(ax, ix, cy + 0.8, ix, cy + 0.05, color=color, lw=1.5)

        # Flow arrows between levels
        self._arr(ax, 3.5, 4.2, 4.5, 4.2)
        self._arr(ax, 7.5, 4.2, 8.5, 4.2)

        return self._save(fig, 'testing_strategy')

    # Generate All
    def generate_all(self):
        """Generate all diagrams and return mapping: section_title -> [paths]."""
        diagrams = {}
        try:
            diagrams['Requirement Analysis (SRS)'] = [self.generate_use_case()]
            print("  Generated: Use Case Diagram")
        except Exception as e:
            print(f"  Diagram error (use_case): {e}")

        try:
            path = self.generate_pipeline_workflow()
            diagrams['Proposed System'] = [path]
            print("  Generated: Pipeline Workflow Diagram")
        except Exception as e:
            print(f"  Diagram error (pipeline): {e}")

        try:
            arch = self.generate_system_architecture()
            flow = self.generate_data_flow()
            diagrams['System Architecture & Design'] = [arch, flow]
            print("  Generated: Architecture + Data Flow Diagrams")
        except Exception as e:
            print(f"  Diagram error (architecture): {e}")

        try:
            diagrams['Testing'] = [self.generate_testing_strategy()]
            print("  Generated: Testing Strategy Diagram")
        except Exception as e:
            print(f"  Diagram error (testing): {e}")

        return diagrams
