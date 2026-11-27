"""Dynamic Academic Diagram Generator using Matplotlib + LLM-tailored component labels."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import get_logger
from src.llm_factory import BaseLLMClient, get_llm

logger = get_logger(__name__)

DIAGRAM_LABELS: dict[str, list[str]] = {
    "Requirement Analysis (SRS)": ["Use Case Diagram"],
    "Proposed System": ["Report Generation Pipeline"],
    "Methodology": ["System Methodology Pipeline"],
    "System Architecture & Design": ["System Architecture Diagram", "Data Flow Diagram"],
    "Testing": ["Testing & Evaluation Strategy"],
    "Results & Discussion": ["CSV Statistical Analysis"],
}


class DiagramGenerator:
    """Generates clean, publication-ready academic diagrams saved persistently per report."""

    def __init__(
        self,
        topic: str,
        output_dir: str | Path | None = None,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.topic = topic
        self.output_dir = Path(output_dir or tempfile.mkdtemp(prefix="report_diagrams_"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._llm = llm
        self.BG = "#FAFAFA"

    def _fig(self, w: float = 12, h: float = 7):
        fig, ax = plt.subplots(figsize=(w, h))
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.axis("off")
        fig.patch.set_facecolor(self.BG)
        ax.set_facecolor(self.BG)
        return fig, ax

    def _box(self, ax, cx: float, cy: float, w: float, h: float, text: str, color: str, fs: float = 9):
        patch = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.12",
            facecolor=color,
            edgecolor="#B0BEC5",
            linewidth=1.4,
        )
        ax.add_patch(patch)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="white", fontweight="bold")

    def _arr(self, ax, x1: float, y1: float, x2: float, y2: float, color: str = "#546E7A", lw: float = 1.8, dash: bool = False):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": lw,
                "linestyle": "dashed" if dash else "solid",
            },
        )

    def _txt(self, ax, x: float, y: float, text: str, fs: float = 8, color: str = "#212121", ha: str = "center", style: str = "normal"):
        ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va="center", style=style)

    def _band(self, ax, y: float, h: float, color: str, label: str, w: float = 13.4):
        rect = plt.Rectangle(
            (0.3, y), w, h, facecolor=color, edgecolor="#E0E0E0", linewidth=0.8, alpha=0.45, zorder=0
        )
        ax.add_patch(rect)
        self._txt(ax, 13.4, y + h / 2, label, fs=7.5, color="#546E7A", style="italic", ha="right")

    def _save(self, fig, name: str) -> str:
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=self.BG, pad_inches=0.25)
        plt.close(fig)
        return str(path)

    def _get_dynamic_labels(self, diagram_type: str, default_labels: list[str]) -> list[str]:
        """Tailor diagram box labels to the topic using the configured LLM; falls back gracefully."""
        client = self._llm
        if client is None:
            try:
                client = get_llm()
            except Exception:  # noqa: BLE001
                return default_labels

        prompts = {
            "use_case": (
                f"Provide exactly 9 short 2-4 word labels for a Use Case diagram about '{self.topic}': "
                '2 actors followed by 7 use cases, as a JSON array of strings.'
            ),
            "pipeline": (
                f"Provide exactly 8 sequential 2-4 word pipeline stage labels for '{self.topic}' "
                "as a JSON array of strings."
            ),
            "data_flow": (
                f"Provide exactly 9 short 2-3 word data flow stage labels for '{self.topic}' "
                "as a JSON array of strings."
            ),
            "architecture": (
                f"Provide exactly 11 short 2-4 word system architecture component labels for '{self.topic}' "
                "(3 input, 3 retrieval/data, 3 core processing, 2 output) as a JSON array of strings."
            ),
            "testing": (
                f"Provide exactly 10 short 2-3 word testing & evaluation items for '{self.topic}' "
                "(4 unit, 3 integration, 3 metrics) as a JSON array of strings."
            ),
        }
        user_msg = prompts.get(diagram_type)
        if not user_msg:
            return default_labels

        try:
            response = client.generate(
                "Output ONLY a valid JSON array of concise 2-4 word strings. No markdown fences.",
                user_msg,
                temperature=0.1,
                max_output_tokens=250,
            )
            match = re.search(r"\[.*\]", response, flags=re.DOTALL)
            if not match:
                return default_labels
            parsed = json.loads(match.group(0))
            if not isinstance(parsed, list) or len(parsed) != len(default_labels):
                return default_labels

            formatted: list[str] = []
            for raw in parsed:
                text = str(raw).strip()[:28]
                if " " in text and "\n" not in text and len(text) > 12:
                    mid = len(text) // 2
                    spaces = [m.start() for m in re.finditer(" ", text)]
                    split_at = min(spaces, key=lambda idx: abs(idx - mid))
                    text = text[:split_at] + "\n" + text[split_at + 1 :]
                formatted.append(text)
            return formatted
        except Exception as exc:  # noqa: BLE001
            logger.debug("Using default labels for %s diagram (%s)", diagram_type, exc)
            return default_labels

    def generate_system_architecture(self) -> str:
        fig, ax = self._fig(14, 9)
        self._txt(ax, 7, 8.6, "System Architecture", fs=16, color="#1A237E")
        self._txt(ax, 7, 8.2, self.topic[:90], fs=9, color="#607D8B", style="italic")

        labels = self._get_dynamic_labels(
            "architecture",
            [
                "User Input\n(Topic + Files)",
                "Multimodal\nProcessor",
                "Hierarchical\nPlanner",
                "Query\nGenerator",
                "FAISS + GraphRAG\nRetriever",
                "CrossEncoder\nReranker",
                "Grounded LLM\nGenerator",
                "Sentence NLI\nEvaluator",
                "Reflection\nController",
                "Citation & Report\nAggregator",
                "Multi-Format Export\n(DOCX / PDF / MD)",
            ],
        )

        self._band(ax, 6.2, 1.5, "#E3F2FD", "Input Layer")
        self._band(ax, 4.2, 1.5, "#E8F5E9", "Retrieval Layer")
        self._band(ax, 2.2, 1.5, "#FFF3E0", "Generation & NLI Layer")
        self._band(ax, 0.3, 1.5, "#FFEBEE", "Output Layer")

        self._box(ax, 2.5, 6.95, 2.8, 0.9, labels[0], "#1565C0")
        self._box(ax, 6.0, 6.95, 2.8, 0.9, labels[1], "#1E88E5")
        self._box(ax, 9.5, 6.95, 2.8, 0.9, labels[2], "#1565C0")

        self._box(ax, 2.5, 4.95, 2.8, 0.9, labels[3], "#2E7D32")
        self._box(ax, 6.0, 4.95, 2.8, 0.9, labels[4], "#43A047")
        self._box(ax, 9.5, 4.95, 2.8, 0.9, labels[5], "#2E7D32")
        self._box(ax, 12.4, 4.95, 1.6, 0.9, "Hybrid\nKB", "#6A1B9A", fs=8)

        self._box(ax, 2.5, 2.95, 2.8, 0.9, labels[6], "#E65100")
        self._box(ax, 6.0, 2.95, 2.8, 0.9, labels[7], "#F57C00")
        self._box(ax, 9.5, 2.95, 2.8, 0.9, labels[8], "#E65100")

        self._box(ax, 4.2, 1.05, 3.6, 0.9, labels[9], "#C62828")
        self._box(ax, 9.5, 1.05, 3.6, 0.9, labels[10], "#E53935")

        for x1, y1, x2, y2 in [
            (3.9, 6.95, 4.6, 6.95), (7.4, 6.95, 8.1, 6.95),
            (2.5, 6.5, 2.5, 5.4), (6.0, 6.5, 6.0, 5.4), (9.5, 6.5, 9.5, 5.4),
            (3.9, 4.95, 4.6, 4.95), (7.4, 4.95, 8.1, 4.95), (10.9, 4.95, 11.6, 4.95),
            (2.5, 4.5, 2.5, 3.4), (6.0, 4.5, 6.0, 3.4),
            (3.9, 2.95, 4.6, 2.95), (7.4, 2.95, 8.1, 2.95),
            (4.2, 2.5, 4.2, 1.5), (6.0, 1.05, 7.7, 1.05),
        ]:
            self._arr(ax, x1, y1, x2, y2)

        self._arr(ax, 9.5, 3.45, 3.9, 3.45, color="#6A1B9A", dash=True)
        self._txt(ax, 6.7, 3.65, "Reformulate & retry if confidence < threshold", fs=7.5, color="#6A1B9A", style="italic")
        return self._save(fig, "system_architecture")

    def generate_data_flow(self) -> str:
        fig, ax = self._fig(14, 6)
        self._txt(ax, 7, 5.6, "Data Flow Diagram", fs=16, color="#1A237E")
        self._txt(ax, 7, 5.2, self.topic[:90], fs=9, color="#607D8B", style="italic")

        labels = self._get_dynamic_labels(
            "data_flow",
            [
                "User\nInput", "Multimodal\nParsing", "Query\nGeneration",
                "Hybrid\nRetrieval", "Grounded\nGeneration", "Sentence\nNLI Check",
                "Reflection\nLoop", "Global\nAggregation", "Exported\nReport",
            ],
        )

        nodes = [
            (1.5, 3.2, labels[0], "#1565C0"),
            (4.0, 3.2, labels[1], "#1E88E5"),
            (6.5, 3.2, labels[2], "#2E7D32"),
            (9.0, 3.2, labels[3], "#43A047"),
            (11.5, 3.2, labels[4], "#E65100"),
            (9.0, 1.1, labels[5], "#F57C00"),
            (6.5, 1.1, labels[6], "#6A1B9A"),
            (4.0, 1.1, labels[7], "#C62828"),
            (1.5, 1.1, labels[8], "#E53935"),
        ]
        for cx, cy, text, color in nodes:
            self._box(ax, cx, cy, 2.0, 0.9, text, color, fs=8.5)

        for a in [
            (2.5, 3.2, 3.0, 3.2), (5.0, 3.2, 5.5, 3.2), (7.5, 3.2, 8.0, 3.2),
            (10.0, 3.2, 10.5, 3.2), (11.5, 2.75, 11.5, 1.1), (11.5, 1.1, 10.0, 1.1),
            (8.0, 1.1, 7.5, 1.1), (5.5, 1.1, 5.0, 1.1), (3.0, 1.1, 2.5, 1.1),
        ]:
            self._arr(ax, *a)

        self._arr(ax, 6.5, 1.55, 6.5, 2.75, color="#6A1B9A", dash=True)
        self._txt(ax, 5.75, 2.15, "Retry\nquery", fs=7.5, color="#6A1B9A", style="italic")
        return self._save(fig, "data_flow")

    def generate_pipeline_workflow(self) -> str:
        fig, ax = self._fig(10, 12)
        self._txt(ax, 5, 11.55, "Autonomous Generation Workflow", fs=15, color="#1A237E")
        self._txt(ax, 5, 11.15, self.topic[:75], fs=9, color="#607D8B", style="italic")

        labels = self._get_dynamic_labels(
            "pipeline",
            [
                "Receive Topic &\nMultimodal Files",
                "Index FAISS +\nGraphRAG Triplets",
                "Generate Structured\nAcademic Outline",
                "Generate Targeted\nSection Queries",
                "Hybrid Retrieval &\nCrossEncoder Rerank",
                "Citation-Grounded\nLLM Synthesis",
                "Sentence-Level NLI\nConfidence Audit",
                "Single-Pass Citations\n& Multi-Format Export",
            ],
        )

        steps = [
            (4.8, 10.4, labels[0], "#1565C0"),
            (4.8, 9.1, labels[1], "#1E88E5"),
            (4.8, 7.8, labels[2], "#2E7D32"),
            (4.8, 6.5, labels[3], "#43A047"),
            (4.8, 5.2, labels[4], "#388E3C"),
            (4.8, 3.9, labels[5], "#E65100"),
            (4.8, 2.6, labels[6], "#F57C00"),
            (4.8, 1.0, labels[7], "#C62828"),
        ]
        for cx, cy, text, color in steps:
            self._box(ax, cx, cy, 3.6, 0.8, text, color, fs=9.5)

        for i in range(len(steps) - 1):
            self._arr(ax, 4.8, steps[i][1] - 0.4, 4.8, steps[i + 1][1] + 0.4)

        self._txt(ax, 8.1, 2.6, "Score >=\nthreshold?", fs=8.5, color="#E65100")
        self._arr(ax, 6.6, 2.6, 7.3, 2.6, color="#E65100")
        self._txt(ax, 8.1, 1.85, "YES", fs=8.5, color="#2E7D32")
        self._arr(ax, 8.1, 2.1, 8.1, 1.0, color="#2E7D32")
        self._arr(ax, 8.1, 1.0, 6.6, 1.0, color="#2E7D32")

        self._txt(ax, 9.1, 3.95, "NO\n(Reflect)", fs=8, color="#C62828")
        self._arr(ax, 8.5, 2.95, 8.9, 5.2, color="#C62828", dash=True)
        self._arr(ax, 8.9, 5.2, 6.6, 5.2, color="#C62828", dash=True)
        return self._save(fig, "pipeline_workflow")

    def generate_use_case(self) -> str:
        fig, ax = self._fig(12, 7)
        self._txt(ax, 6, 6.6, "Use Case Diagram", fs=16, color="#1A237E")
        self._txt(ax, 6, 6.2, self.topic[:85], fs=9, color="#607D8B", style="italic")

        labels = self._get_dynamic_labels(
            "use_case",
            [
                "Researcher /\nStudent",
                "API Client /\nReviewer",
                "Upload Multimodal\nSources",
                "Select Academic\nTemplate",
                "Run Hybrid\nGraphRAG",
                "Inspect NLI\nAudit Scores",
                "Export DOCX /\nPDF / LaTeX",
                "Query REST\nEndpoints",
                "Reload Saved\nHistory",
            ],
        )

        boundary = plt.Rectangle(
            (3.0, 0.5), 6.4, 5.4, facecolor="#E8EAF6", edgecolor="#3F51B5", linewidth=1.8, linestyle="--", alpha=0.35
        )
        ax.add_patch(boundary)
        self._txt(ax, 6.2, 5.65, self.topic[:42], fs=10, color="#3F51B5")

        for ay, label in [(4.5, labels[0]), (2.2, labels[1])]:
            self._box(ax, 1.2, ay, 2.0, 0.85, label, "#37474F", fs=8.5)

        cases = [
            (4.8, 4.9, labels[2]),
            (4.8, 3.9, labels[3]),
            (4.8, 2.9, labels[4]),
            (4.8, 1.9, labels[5]),
            (4.8, 0.95, labels[6]),
            (7.9, 3.8, labels[7]),
            (7.9, 2.1, labels[8]),
        ]
        for cx, cy, text in cases:
            self._box(ax, cx, cy, 2.3, 0.72, text, "#3F51B5", fs=8)

        for target_y in (4.9, 3.9, 2.9, 1.9, 0.95):
            self._arr(ax, 2.2, 4.5, 3.65, target_y, color="#78909C", lw=1.1)
        for target_y in (3.8, 2.1):
            self._arr(ax, 2.2, 2.2, 6.75, target_y, color="#78909C", lw=1.1)

        return self._save(fig, "use_case")

    def generate_testing_strategy(self) -> str:
        fig, ax = self._fig(12, 6)
        self._txt(ax, 6, 5.55, "Testing & Evaluation Strategy", fs=16, color="#1A237E")
        self._txt(ax, 6, 5.15, self.topic[:85], fs=9, color="#607D8B", style="italic")

        labels = self._get_dynamic_labels(
            "testing",
            [
                "Citation\nHygiene", "GraphRAG\nTraversal", "NLI Label\nMapping", "Exporters\nValidation",
                "Hybrid RAG\nPipeline", "Reflection\nRetries", "FastAPI\nRoutes",
                "NLI\nFaithfulness", "Citation\nCoverage", "Latency &\nThroughput",
            ],
        )

        levels = [
            (2.2, 3.0, "Unit Testing", "#1565C0", labels[0:4]),
            (6.0, 3.0, "Integration\nTesting", "#2E7D32", labels[4:7]),
            (9.8, 3.0, "Evaluation\nMetrics", "#E65100", labels[7:10]),
        ]
        for cx, cy, title, color, items in levels:
            self._box(ax, cx, cy + 1.2, 3.0, 0.8, title, color, fs=10.5)
            spread = 1.05 if len(items) == 4 else 1.2
            offset = (len(items) - 1) * spread / 2.0
            for idx, item in enumerate(items):
                ix = cx - offset + idx * spread
                self._box(ax, ix, cy - 0.4, 0.98, 0.72, item, color, fs=7)
                self._arr(ax, ix, cy + 0.8, ix, cy - 0.04, color=color, lw=1.3)

        self._arr(ax, 3.7, 4.2, 4.5, 4.2)
        self._arr(ax, 7.5, 4.2, 8.3, 4.2)
        return self._save(fig, "testing_strategy")

    def generate_all(self, section_titles: list[str] | None = None) -> dict[str, list[str]]:
        """Generate relevant diagrams mapped to section titles present in the active plan."""
        present = set(section_titles) if section_titles else None
        diagrams: dict[str, list[str]] = {}

        def _want(title: str) -> bool:
            return present is None or title in present

        if _want("Requirement Analysis (SRS)"):
            diagrams["Requirement Analysis (SRS)"] = [self.generate_use_case()]

        if _want("Proposed System"):
            diagrams["Proposed System"] = [self.generate_pipeline_workflow()]
        elif _want("Methodology"):
            diagrams["Methodology"] = [self.generate_pipeline_workflow()]

        if _want("System Architecture & Design"):
            diagrams["System Architecture & Design"] = [
                self.generate_system_architecture(),
                self.generate_data_flow(),
            ]

        if _want("Testing"):
            diagrams["Testing"] = [self.generate_testing_strategy()]

        logger.info("Generated %d diagrams across %d sections.", sum(len(v) for v in diagrams.values()), len(diagrams))
        return diagrams
