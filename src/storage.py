"""Persistent local storage for generated reports and their diagrams."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from src.config import config, get_logger
from src.schemas import ReportBundle

logger = get_logger(__name__)


class ReportStorage:
    """Stores each report bundle and its PNG diagrams inside ``history/<report_id>/``."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir or config.history_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.base_dir / "history_index.json"

    def report_dir(self, report_id: str) -> Path:
        path = self.base_dir / report_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def diagrams_dir(self, report_id: str) -> Path:
        path = self.report_dir(report_id) / "diagrams"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_bundle(self, bundle: ReportBundle) -> Path:
        """Persist a ReportBundle and update the O(1) index file."""
        rid = bundle.metadata.report_id
        rdir = self.report_dir(rid)
        target = rdir / "report.json"
        target.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")

        index = self.list_reports()
        index = [item for item in index if item.get("report_id") != rid]
        index.insert(
            0,
            {
                "report_id": rid,
                "topic": bundle.metadata.topic,
                "template": bundle.metadata.template,
                "created_at": bundle.metadata.created_at,
                "average_confidence": bundle.metadata.average_confidence,
                "total_unique_sources": bundle.metadata.total_unique_sources,
                "generation_time_seconds": bundle.metadata.generation_time_seconds,
            },
        )
        self.index_file.write_text(json.dumps(index, indent=2), encoding="utf-8")
        logger.info("Saved report bundle %s to %s", rid, target)
        return target

    def list_reports(self) -> list[dict[str, Any]]:
        """Read lightweight metadata index for fast sidebar & API listing."""
        if not self.index_file.exists():
            return []
        try:
            data = json.loads(self.index_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed reading history index: %s", exc)
            return []

    def load_bundle(self, report_id: str) -> ReportBundle | None:
        """Load a full ReportBundle by ID."""
        target = self.base_dir / report_id / "report.json"
        if not target.exists():
            return None
        try:
            return ReportBundle.model_validate_json(target.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed loading report %s: %s", report_id, exc)
            return None

    def delete_report(self, report_id: str) -> bool:
        """Delete a persisted report directory and remove it from the index."""
        rdir = self.base_dir / report_id
        existed = rdir.exists()
        if existed:
            shutil.rmtree(rdir, ignore_errors=True)
        index = [item for item in self.list_reports() if item.get("report_id") != report_id]
        self.index_file.write_text(json.dumps(index, indent=2), encoding="utf-8")
        return existed
