"""Optional YARA rule-matching engine with graceful fallback.

If ``yara-python`` is not installed, ``is_available()`` returns ``False`` and
every scan returns a clean disabled status without raising an error.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    import yara  # type: ignore

    _YARA_AVAILABLE = True
except ImportError:
    yara = None  # type: ignore
    _YARA_AVAILABLE = False


def is_available() -> bool:
    """Return True if ``yara-python`` is importable in the current environment."""
    return _YARA_AVAILABLE


@dataclass(frozen=True)
class YaraMatch:
    """Single YARA rule match with metadata."""

    rule: str
    severity: str
    description: str
    tags: list[str] = field(default_factory=list)
    source_file: str = ""


@dataclass
class YaraScanResult:
    """Structured result of scanning a PE binary with TriageLens YARA rules."""

    available: bool
    status_message: str
    matches: list[YaraMatch] = field(default_factory=list)
    match_count: int = 0
    high_severity_count: int = 0
    scan_time_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


class YaraEngine:
    """Compiles and runs ``.yar`` rules from a directory, degrading gracefully if YARA is absent."""

    def __init__(self, rules_dir: Path | str | None = None) -> None:
        self.rules_dir = Path(rules_dir) if rules_dir else None
        self._compiled: list[tuple[str, Any]] = []
        self.load_warnings: list[str] = []

        if not _YARA_AVAILABLE:
            logger.info("YARA disabled (yara-python is not installed).")
            return

        if self.rules_dir and self.rules_dir.exists():
            self._compile_directory(self.rules_dir)
        else:
            self.load_warnings.append(f"YARA rules directory not found: {self.rules_dir}")

    def _compile_directory(self, directory: Path) -> None:
        rule_files = sorted(
            [*directory.glob("*.yar"), *directory.glob("*.yara")],
            key=lambda p: p.name.lower(),
        )
        for rf in rule_files:
            try:
                compiled = yara.compile(filepath=str(rf))
                self._compiled.append((rf.name, compiled))
            except Exception as exc:
                msg = f"Failed to compile YARA rule file '{rf.name}': {exc}"
                logger.warning(msg)
                self.load_warnings.append(msg)

    @property
    def loaded_rule_files(self) -> list[str]:
        return [name for name, _ in self._compiled]

    def scan_bytes(self, data: bytes, timeout: int = 10) -> YaraScanResult:
        """Scan raw file bytes in memory with all compiled YARA rules."""
        t0 = time.perf_counter()
        if not _YARA_AVAILABLE:
            return YaraScanResult(
                available=False,
                status_message="YARA disabled (not installed)",
            )

        if not self._compiled:
            return YaraScanResult(
                available=True,
                status_message="YARA enabled (no rule files loaded)",
                warnings=list(self.load_warnings),
            )

        matches: list[YaraMatch] = []
        warnings = list(self.load_warnings)
        for source_name, compiled in self._compiled:
            try:
                raw_hits = compiled.match(data=data, timeout=timeout)
                for hit in raw_hits:
                    meta = getattr(hit, "meta", {}) or {}
                    severity = str(meta.get("severity", "medium")).lower()
                    description = str(meta.get("description", "Matched heuristic YARA rule"))
                    tags = [str(t) for t in (getattr(hit, "tags", []) or [])]
                    matches.append(
                        YaraMatch(
                            rule=str(hit.rule),
                            severity=severity,
                            description=description,
                            tags=tags,
                            source_file=source_name,
                        )
                    )
            except Exception as exc:
                warnings.append(f"YARA scan error in '{source_name}': {exc}")

        high_sev = sum(1 for m in matches if m.severity in ("high", "critical"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = (
            f"YARA enabled ({len(self._compiled)} rule file(s), {len(matches)} match(es))"
        )
        return YaraScanResult(
            available=True,
            status_message=status,
            matches=matches,
            match_count=len(matches),
            high_severity_count=high_sev,
            scan_time_ms=round(elapsed_ms, 2),
            warnings=warnings,
        )

    def scan_file(self, file_path: Path | str, max_size_bytes: int = 50 * 1024 * 1024) -> YaraScanResult:
        """Read a file safely in binary mode and scan its bytes with YARA."""
        if not _YARA_AVAILABLE:
            return YaraScanResult(
                available=False,
                status_message="YARA disabled (not installed)",
            )
        path = Path(file_path)
        if not path.exists() or path.stat().st_size > max_size_bytes:
            return YaraScanResult(
                available=True,
                status_message="YARA scan skipped (file missing or exceeds size limit)",
            )
        return self.scan_bytes(path.read_bytes())
