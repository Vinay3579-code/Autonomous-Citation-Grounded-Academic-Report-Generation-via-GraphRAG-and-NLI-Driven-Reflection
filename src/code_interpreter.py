"""Safe CSV Exploratory Data Analysis (EDA) and visualization engine.

Replaces the legacy broken Docker `--network none` + `pip install` execution path
with a fast, deterministic, zero-arbitrary-code-execution pandas/matplotlib
statistical analyzer, plus optional AST-validated Docker execution against a
pre-built offline sandbox image.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.config import config, get_logger
from src.llm_factory import BaseLLMClient

logger = get_logger(__name__)

_FORBIDDEN_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "requests",
    "httpx",
    "pathlib",
    "ctypes",
    "importlib",
}
_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "system", "popen"}


def validate_python_ast(code: str) -> tuple[bool, str]:
    """Verify generated Python code contains no unsafe imports or builtins."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Syntax error in generated script: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                return False, f"Forbidden import from: {root}"
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in _FORBIDDEN_CALLS:
                return False, f"Forbidden call: {func_name}"
    return True, "ok"


class CodeInterpreter:
    """Safe statistical analyzer and chart generator for uploaded CSV datasets."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.output_dir = Path(output_dir or tempfile.mkdtemp(prefix="interpreter_out_"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm

    def _deterministic_eda(self, csv_path: Path, topic: str) -> tuple[str | None, str]:
        """Run safe, deterministic pandas + matplotlib statistical profiling."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import pandas as pd
        except ImportError as exc:
            logger.warning("pandas/matplotlib unavailable for CSV analysis: %s", exc)
            return None, f"CSV profiling skipped (missing dependency: {exc})"

        try:
            df = pd.read_csv(csv_path)
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="latin-1")
        except Exception as exc:  # noqa: BLE001
            return None, f"Failed to parse CSV '{csv_path.name}': {exc}"

        rows, cols = df.shape
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()
        missing_total = int(df.isna().sum().sum())

        lines = [
            f"Dataset Shape: {rows:,} rows x {cols} columns ({missing_total:,} missing cells).",
            f"Numeric Columns ({len(numeric_cols)}): {', '.join(numeric_cols[:10]) or 'None'}.",
            f"Categorical Columns ({len(cat_cols)}): {', '.join(cat_cols[:10]) or 'None'}.",
        ]

        if numeric_cols:
            desc = df[numeric_cols].describe().round(3)
            lines.append("Summary Statistics (mean / std / min / max):")
            for col in numeric_cols[:6]:
                stats = desc[col]
                lines.append(
                    f"  - {col}: mean={stats['mean']}, std={stats['std']}, "
                    f"min={stats['min']}, max={stats['max']}"
                )

        # Compute strongest numeric correlation if >= 2 numeric columns
        corr_matrix = None
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr(numeric_only=True)
            best_pair: tuple[str, str, float] | None = None
            for i, c1 in enumerate(numeric_cols):
                for c2 in numeric_cols[i + 1 :]:
                    val = corr_matrix.loc[c1, c2]
                    if pd.notna(val) and (best_pair is None or abs(val) > abs(best_pair[2])):
                        best_pair = (c1, c2, float(val))
            if best_pair is not None:
                lines.append(
                    f"Strongest Linear Correlation: '{best_pair[0]}' vs '{best_pair[1]}' "
                    f"(Pearson r = {best_pair[2]:.3f})."
                )

        # Generate a clean publication-grade plot
        plot_path = self.output_dir / f"{csv_path.stem}_eda.png"
        try:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            fig.patch.set_facecolor("#FAFAFA")
            ax.set_facecolor("#FAFAFA")

            if corr_matrix is not None and len(numeric_cols) >= 2:
                top_cols = numeric_cols[:8]
                sub_corr = corr_matrix.loc[top_cols, top_cols]
                im = ax.imshow(sub_corr.values, cmap="coolwarm", vmin=-1, vmax=1)
                ax.set_xticks(range(len(top_cols)))
                ax.set_yticks(range(len(top_cols)))
                ax.set_xticklabels(top_cols, rotation=35, ha="right", fontsize=8)
                ax.set_yticklabels(top_cols, fontsize=8)
                for r in range(len(top_cols)):
                    for c in range(len(top_cols)):
                        ax.text(
                            c,
                            r,
                            f"{sub_corr.values[r, c]:.2f}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="#111111",
                        )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(f"Feature Correlation Matrix ({csv_path.name})", fontsize=11, pad=10)
            elif len(numeric_cols) == 1:
                col = numeric_cols[0]
                df[col].dropna().plot(kind="hist", bins=20, ax=ax, color="#1565C0", edgecolor="white")
                ax.set_title(f"Distribution of {col} ({csv_path.name})", fontsize=11)
                ax.set_xlabel(col)
                ax.set_ylabel("Frequency")
            elif cat_cols:
                col = cat_cols[0]
                counts = df[col].astype(str).value_counts().head(10)
                counts.plot(kind="bar", ax=ax, color="#2E7D32")
                ax.set_title(f"Top Categories in {col} ({csv_path.name})", fontsize=11)
                ax.set_ylabel("Count")
                plt.xticks(rotation=30, ha="right", fontsize=8)
            else:
                plt.close(fig)
                return None, "\n".join(lines)

            fig.tight_layout()
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return str(plot_path), "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed generating CSV EDA plot: %s", exc)
            return None, "\n".join(lines)

    def _docker_sandbox_eda(self, csv_path: Path, topic: str) -> tuple[str | None, str]:
        """Optional offline Docker execution against a pre-built image containing pandas+matplotlib."""
        if self.llm is None:
            return self._deterministic_eda(csv_path, topic)

        sandbox_image = os.getenv("CODE_SANDBOX_IMAGE", "report-agent-sandbox:latest")
        copied_csv = self.output_dir / "dataset.csv"
        shutil.copy2(csv_path, copied_csv)

        import pandas as pd

        df_head = pd.read_csv(copied_csv, nrows=5)
        system_msg = (
            "Write pure Python code using ONLY pandas and matplotlib.pyplot. "
            "No markdown backticks, no os/sys/subprocess imports."
        )
        user_msg = (
            f"Analyze '/app/dataset.csv' for topic '{topic}'.\n"
            f"Columns: {', '.join(df_head.columns)}\n"
            "Save one matplotlib chart to '/app/analysis_plot.png' and print a concise 2-sentence summary."
        )
        code = self.llm.generate(system_msg, user_msg, temperature=0.0, max_output_tokens=500)
        code = code.replace("```python", "").replace("```", "").strip()

        is_safe, reason = validate_python_ast(code)
        if not is_safe:
            logger.warning("AST check rejected generated script (%s); using deterministic EDA.", reason)
            return self._deterministic_eda(csv_path, topic)

        script_path = self.output_dir / "generated_script.py"
        script_path.write_text(
            "import matplotlib\nmatplotlib.use('Agg')\n" + code,
            encoding="utf-8",
        )

        host_dir = str(self.output_dir.resolve()).replace("\\", "/")
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "1g",
            "--cpus", "1.0",
            "-v", f"{host_dir}:/app",
            "-w", "/app",
            sandbox_image,
            "python", "generated_script.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                logger.warning("Docker sandbox failed (%s); falling back to deterministic EDA.", proc.stderr[:200])
                return self._deterministic_eda(csv_path, topic)
            plot_file = self.output_dir / "analysis_plot.png"
            return (str(plot_file) if plot_file.exists() else None), proc.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Docker sandbox unavailable (%s); falling back to deterministic EDA.", exc)
            return self._deterministic_eda(csv_path, topic)

    def analyze_csv(self, csv_path: str | Path, topic: str = "") -> tuple[str | None, str]:
        """Analyze a CSV file and return ``(plot_path, summary_text)``."""
        path = Path(csv_path)
        if not path.exists():
            return None, f"CSV file not found: {path}"
        if config.enable_docker_sandbox:
            return self._docker_sandbox_eda(path, topic)
        return self._deterministic_eda(path, topic)
