"""Self-contained offline HTML and JSON report builder for TriageLens."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from triagelens.safety import sanitize_filename
from triagelens.triage.scorer import TriageResult

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def render_json_report(result: TriageResult) -> str:
    """Serialize a ``TriageResult`` to formatted UTF-8 JSON (no raw sample bytes)."""
    return json.dumps(result.to_dict(), indent=2)


def render_html_report(result: TriageResult) -> str:
    """Render a self-contained offline HTML report with inline CSS (no network calls)."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml", "j2"]),
    )
    template = env.get_template("report.html.j2")
    data = result.to_dict()
    max_shap = max(
        (abs(float(f["shap_value"])) for f in data.get("top_features", [])),
        default=0.0,
    )
    return template.render(r=data, max_shap=max_shap)


def save_reports(
    result: TriageResult,
    out_dir: Path | str,
    fmt: str = "both",
) -> dict[str, Path]:
    """Write HTML and/or JSON reports to ``out_dir`` and return written file paths."""
    fmt_clean = fmt.lower().strip()
    if fmt_clean not in ("html", "json", "both"):
        raise ValueError(f"Unsupported report format '{fmt}'. Choose html, json, or both.")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(str(result.facts.get("filename", "sample")))
    written: dict[str, Path] = {}

    if fmt_clean in ("html", "both"):
        html_path = target_dir / f"{stem}_report.html"
        html_path.write_text(render_html_report(result), encoding="utf-8")
        written["html"] = html_path
        logger.info("Saved HTML report to %s", html_path)

    if fmt_clean in ("json", "both"):
        json_path = target_dir / f"{stem}_report.json"
        json_path.write_text(render_json_report(result), encoding="utf-8")
        written["json"] = json_path
        logger.info("Saved JSON report to %s", json_path)

    return written
