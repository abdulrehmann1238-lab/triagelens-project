"""Entropy and byte-distribution utilities for static PE analysis."""

from __future__ import annotations

import numpy as np


def shannon_entropy(data: bytes | bytearray | memoryview) -> float:
    """Compute byte-level Shannon entropy in bits per byte (range 0.0 to 8.0).

    Higher values (typically > 7.0) indicate compressed, encrypted, or packed data;
    typical x86/x64 machine code ranges between ~5.5 and 6.8; plain text is ~3.5–5.0.
    """
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    nonzero = counts[counts > 0]
    probs = nonzero / float(arr.size)
    entropy = -float(np.sum(probs * np.log2(probs)))
    # Guard against floating point -0.0 or slight overshoot above 8.0
    return max(0.0, min(8.0, entropy))


def coarse_byte_histogram(data: bytes | bytearray | memoryview, num_bins: int = 16) -> list[float]:
    """Return a normalized coarse byte histogram (default 16 bins of 16 byte values each).

    Each bin represents the fraction of bytes falling into a contiguous value range
    (e.g., bin 0 = 0x00..0x0F, bin 15 = 0xF0..0xFF). Values sum to 1.0 for non-empty data.
    """
    if num_bins <= 0 or 256 % num_bins != 0:
        raise ValueError("num_bins must be a positive divisor of 256 (e.g., 16).")
    if not data:
        return [0.0] * num_bins

    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    bin_width = 256 // num_bins
    grouped = counts.reshape(num_bins, bin_width).sum(axis=1)
    total = float(arr.size)
    return [float(c / total) for c in grouped]


def contains_embedded_pe(data: bytes | bytearray) -> bool:
    """Check whether raw bytes contain an embedded PE header (MZ + PE\\x00\\x00 signature).

    Used safely on PE resource payloads to flag droppers or self-extractors without
    parsing or executing the embedded payload.
    """
    if not data or len(data) < 68:
        return False

    start = 0
    # Scan up to 16 candidate 'MZ' occurrences to keep worst-case time bounded
    for _ in range(16):
        idx = data.find(b"MZ", start)
        if idx == -1 or idx + 64 > len(data):
            return False
        e_lfanew = int.from_bytes(data[idx + 60 : idx + 64], "little", signed=False)
        pe_pos = idx + e_lfanew
        if 64 <= e_lfanew <= 1024 and pe_pos + 4 <= len(data):
            if data[pe_pos : pe_pos + 4] == b"PE\x00\x00":
                return True
        start = idx + 2
    return False
