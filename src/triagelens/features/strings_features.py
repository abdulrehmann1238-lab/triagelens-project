"""Safe, bounded printable-string feature extraction for PE files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Printable ASCII sequences of length >= 4
_ASCII_STRING_RE = re.compile(rb"[ -~]{4,}")

# Indicator patterns applied to extracted strings (treated as indicators, never proof)
_URL_RE = re.compile(r"(?i)\b(?:https?|ftp)://[^\s\"'<>]{4,}")
_IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
_REGISTRY_RE = re.compile(
    r"(?i)\b(?:HKEY_LOCAL_MACHINE|HKEY_CURRENT_USER|HKEY_CLASSES_ROOT|HKEY_USERS|HKLM|HKCU|Software\\Microsoft\\Windows)\b"
)
_EXEC_NAME_RE = re.compile(r"(?i)\b[A-Za-z0-9_.-]{2,48}\.(?:exe|dll|sys|bat|ps1|vbs)\b")


@dataclass
class StringExtractionResult:
    """Numeric string statistics plus capped human-readable indicator samples."""

    features: dict[str, float]
    sample_urls: list[str] = field(default_factory=list)
    sample_ips: list[str] = field(default_factory=list)
    sample_registry_paths: list[str] = field(default_factory=list)
    sample_executables: list[str] = field(default_factory=list)
    was_truncated: bool = False


def extract_string_features(
    raw_bytes: bytes,
    max_scan_bytes: int = 2_097_152,
    max_samples_per_type: int = 10,
) -> StringExtractionResult:
    """Extract ASCII string counts and regex-based indicator counts safely.

    Args:
        raw_bytes: Complete binary bytes of the PE file.
        max_scan_bytes: Upper limit of bytes scanned for speed (default 2 MB).
        max_samples_per_type: Maximum sample strings kept per indicator category for display.

    Returns:
        ``StringExtractionResult`` containing numeric features and capped indicator previews.
    """
    total_size = len(raw_bytes)
    was_truncated = total_size > max_scan_bytes
    scan_slice = raw_bytes[:max_scan_bytes]

    matches = _ASCII_STRING_RE.findall(scan_slice)
    total_string_bytes = sum(len(m) for m in matches)
    decoded = [m.decode("ascii", errors="ignore") for m in matches]

    urls: list[str] = []
    ips: list[str] = []
    reg_paths: list[str] = []
    execs: list[str] = []

    url_count = 0
    ip_count = 0
    reg_count = 0
    exec_count = 0

    for text in decoded:
        if _URL_RE.search(text):
            url_count += 1
            if len(urls) < max_samples_per_type and text not in urls:
                urls.append(text[:120])
        if _IP_RE.search(text):
            ip_count += 1
            if len(ips) < max_samples_per_type and text not in ips:
                ips.append(text[:64])
        if _REGISTRY_RE.search(text):
            reg_count += 1
            if len(reg_paths) < max_samples_per_type and text not in reg_paths:
                reg_paths.append(text[:120])
        if _EXEC_NAME_RE.search(text):
            exec_count += 1
            if len(execs) < max_samples_per_type and text not in execs:
                execs.append(text[:80])

    denom = float(len(scan_slice)) if scan_slice else 1.0
    features = {
        "ascii_string_count": float(len(matches)),
        "strings_to_size_ratio": float(total_string_bytes / denom),
        "url_string_count": float(url_count),
        "ip_string_count": float(ip_count),
        "registry_string_count": float(reg_count),
        "executable_string_count": float(exec_count),
    }

    return StringExtractionResult(
        features=features,
        sample_urls=urls,
        sample_ips=ips,
        sample_registry_paths=reg_paths,
        sample_executables=execs,
        was_truncated=was_truncated,
    )
