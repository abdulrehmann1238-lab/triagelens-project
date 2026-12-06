"""Safety guardrails for defensive, static-only PE file analysis.

Requirements implemented:
- FR-S1: Reject files larger than the configured size limit (default 50 MB) and empty files.
- FR-S2: Verify the DOS ``MZ`` magic bytes and parsable ``PE\\x00\\x00`` header.
- FR-S3: Strictly binary read-only file access; never execute, load, or import samples.
- FR-S4: Store uploaded bytes in a random temporary ``.bin`` file and delete on exit.
- FR-S5: Expose a clear static-analysis-only disclaimer.
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SAFETY_DISCLAIMER = "Static analysis only. Do not run unknown files."
DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
DOS_MAGIC = b"MZ"
PE_SIGNATURE = b"PE\x00\x00"
MIN_DOS_HEADER_SIZE = 64  # e_lfanew lives at bytes 60..64


@dataclass(frozen=True)
class SafetyCheckResult:
    """Outcome of static pre-flight safety validation on a candidate file."""

    is_valid_pe: bool
    file_path: Path
    file_size: int
    reason: str
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename for display in reports (removes paths and unsafe characters)."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:128] or "unnamed_sample"


def compute_file_hashes(file_path: Path) -> tuple[str, str]:
    """Compute SHA-256 and MD5 hex digests by streaming raw bytes in binary mode."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def read_file_bytes_safely(
    file_path: Path | str,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> bytes:
    """Read raw file bytes in binary mode after checking existence and size bounds.

    Never executes, imports, or invokes external loaders on the file.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    size = path.stat().st_size
    if size == 0:
        raise ValueError("File is empty (0 bytes).")
    if size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = size / (1024 * 1024)
        raise ValueError(
            f"File exceeds the safety size limit ({actual_mb:.2f} MB > {limit_mb:.1f} MB)."
        )

    with path.open("rb") as handle:
        return handle.read()


def validate_pe_file(
    file_path: Path | str,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> SafetyCheckResult:
    """Validate that a file is within size limits and has a parsable PE header.

    This check operates purely on raw bytes in binary mode and never raises
    on malformed or non-PE inputs; instead it returns a structured result with
    ``is_valid_pe=False`` and a clear human-readable reason.
    """
    path = Path(file_path)
    warnings: list[str] = []

    if not path.exists():
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=0,
            reason=f"File does not exist: {path.name}",
        )
    if not path.is_file():
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=0,
            reason=f"Path is not a regular file: {path.name}",
        )

    try:
        file_size = path.stat().st_size
    except OSError as exc:
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=0,
            reason=f"Unable to access file metadata: {exc}",
        )

    # FR-S1: Empty and oversize checks
    if file_size == 0:
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=0,
            reason="Not a valid PE file: file is empty (0 bytes).",
        )
    if file_size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=file_size,
            reason=(
                f"Rejected: file size ({actual_mb:.2f} MB) exceeds safety limit "
                f"of {limit_mb:.1f} MB."
            ),
        )

    # FR-S2: Binary read-only inspection of MZ magic and PE\0\0 signature
    try:
        with path.open("rb") as handle:
            dos_header = handle.read(MIN_DOS_HEADER_SIZE)
            if len(dos_header) < 2 or dos_header[:2] != DOS_MAGIC:
                return SafetyCheckResult(
                    is_valid_pe=False,
                    file_path=path,
                    file_size=file_size,
                    reason="Not a valid PE file: missing 'MZ' DOS magic bytes.",
                )
            if len(dos_header) < MIN_DOS_HEADER_SIZE:
                return SafetyCheckResult(
                    is_valid_pe=False,
                    file_path=path,
                    file_size=file_size,
                    reason="Not a valid PE file: file is too small to contain a DOS header.",
                )

            (e_lfanew,) = struct.unpack("<I", dos_header[60:64])
            if e_lfanew < MIN_DOS_HEADER_SIZE or e_lfanew + 24 > file_size:
                return SafetyCheckResult(
                    is_valid_pe=False,
                    file_path=path,
                    file_size=file_size,
                    reason=(
                        f"Not a valid PE file: e_lfanew offset ({e_lfanew}) is out of "
                        f"bounds for file size {file_size}."
                    ),
                )

            handle.seek(e_lfanew)
            pe_sig = handle.read(4)
            if pe_sig != PE_SIGNATURE:
                return SafetyCheckResult(
                    is_valid_pe=False,
                    file_path=path,
                    file_size=file_size,
                    reason="Not a valid PE file: missing 'PE\\x00\\x00' NT header signature.",
                )
    except OSError as exc:
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=file_size,
            reason=f"Unable to read file bytes: {exc}",
        )

    # Secondary check: verify pefile can parse headers without crashing
    try:
        import pefile

        pe = pefile.PE(str(path), fast_load=True)
        try:
            if getattr(pe, "PE_TYPE", None) is None:
                warnings.append("PE optional header type could not be determined.")
        finally:
            pe.close()
    except Exception as exc:
        return SafetyCheckResult(
            is_valid_pe=False,
            file_path=path,
            file_size=file_size,
            reason=f"Not a valid PE file: header parsing failed ({exc}).",
        )

    return SafetyCheckResult(
        is_valid_pe=True,
        file_path=path,
        file_size=file_size,
        reason="Valid PE header detected.",
        warnings=warnings,
    )


@contextmanager
def managed_temp_sample(
    raw_bytes: bytes,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> Iterator[Path]:
    """Write uploaded sample bytes to an isolated random ``.bin`` file and delete afterwards.

    Satisfies FR-S4: never preserves executable filenames/extensions (`.exe`, `.dll`)
    and guarantees deletion in a ``finally`` block even if analysis raises an error.
    """
    if len(raw_bytes) == 0:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"Uploaded file ({actual_mb:.2f} MB) exceeds safety limit ({limit_mb:.1f} MB)."
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="triagelens_"))
    temp_file = temp_dir / f"sample_{uuid.uuid4().hex}.bin"
    try:
        temp_file.write_bytes(raw_bytes)
        yield temp_file
    finally:
        try:
            if temp_file.exists():
                temp_file.unlink()
        except OSError as exc:
            logger.warning("Failed to remove temporary sample %s: %s", temp_file, exc)
        try:
            if temp_dir.exists():
                temp_dir.rmdir()
        except OSError as exc:
            logger.warning("Failed to remove temporary directory %s: %s", temp_dir, exc)
