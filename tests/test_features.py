"""Tests for static PE feature extraction (Phase 2).

Uses a programmatically constructed minimal valid PE32 binary (completely benign,
zero executable payload — just valid headers and two dummy sections) plus malformed
PE inputs and an optional read-only check on a benign Windows system executable.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from triagelens.features.entropy import (
    coarse_byte_histogram,
    contains_embedded_pe,
    shannon_entropy,
)
from triagelens.features.pe_features import extract_pe_features
from triagelens.features.strings_features import extract_string_features
from triagelens.safety import validate_pe_file


def build_minimal_synthetic_pe(
    section_names: tuple[bytes, bytes] = (b".text\x00\x00\x00", b".data\x00\x00\x00"),
    text_payload: bytes | None = None,
    data_payload: bytes | None = None,
    text_characteristics: int = 0x60000020,  # CODE | EXECUTE | READ
) -> bytes:
    """Construct a minimal, structurally valid, completely benign PE32 binary in memory.

    Contains only header bytes and benign ASCII/padding data; never contains shellcode
    or executable instructions of interest.
    """
    e_lfanew = 0x80
    # DOS header (64 bytes) + 64 bytes stub padding = 128 bytes (0x80)
    dos_header = bytearray(e_lfanew)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<H", dos_header, 2, 144)  # e_cblp
    struct.pack_into("<H", dos_header, 4, 3)  # e_cp
    struct.pack_into("<H", dos_header, 8, 4)  # e_cparhdr
    struct.pack_into("<H", dos_header, 12, 0xFFFF)  # e_maxalloc
    struct.pack_into("<H", dos_header, 16, 184)  # e_sp
    struct.pack_into("<I", dos_header, 60, e_lfanew)  # e_lfanew

    # COFF File Header (20 bytes)
    machine = 0x014C  # IMAGE_FILE_MACHINE_I386
    num_sections = 2
    timestamp = 1700000000  # 2023-11-14 UTC (valid year)
    size_of_opt_header = 224  # standard PE32 optional header with 16 data directories
    characteristics = 0x0102  # EXECUTABLE_IMAGE | 32BIT_MACHINE
    file_header = struct.pack(
        "<HHIIIHH",
        machine,
        num_sections,
        timestamp,
        0,
        0,
        size_of_opt_header,
        characteristics,
    )

    # Optional Header Standard + Windows fields (96 bytes) + 16 Data Directories (128 bytes) = 224
    opt_header = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x10B,  # Magic = PE32
        14,  # MajorLinkerVersion
        0,  # MinorLinkerVersion
        512,  # SizeOfCode
        512,  # SizeOfInitializedData
        0,  # SizeOfUninitializedData
        0x1000,  # AddressOfEntryPoint
        0x1000,  # BaseOfCode
        0x2000,  # BaseOfData
        0x00400000,  # ImageBase (standard)
        0x1000,  # SectionAlignment
        0x200,  # FileAlignment
        6,  # MajorOperatingSystemVersion
        0,  # MinorOperatingSystemVersion
        1,  # MajorImageVersion
        0,  # MinorImageVersion
        6,  # MajorSubsystemVersion
        0,  # MinorSubsystemVersion
        0,  # Win32VersionValue
        0x3000,  # SizeOfImage (multiple of SectionAlignment)
        0x200,  # SizeOfHeaders (multiple of FileAlignment)
        0,  # CheckSum
        3,  # Subsystem (CUI)
        0x8140,  # DllCharacteristics (DYNAMIC_BASE | NX_COMPAT | TERMINAL_SERVER_AWARE)
        0x100000,  # SizeOfStackReserve
        0x1000,  # SizeOfStackCommit
        0x100000,  # SizeOfHeapReserve
        0x1000,  # SizeOfHeapCommit
        0,  # LoaderFlags
        16,  # NumberOfRvaAndSizes
    )
    data_directories = b"\x00" * (16 * 8)

    # Section Headers (40 bytes each)
    sec1_hdr = struct.pack(
        "<8sIIIIIIHHI",
        section_names[0][:8].ljust(8, b"\x00"),
        0x200,  # VirtualSize
        0x1000,  # VirtualAddress
        0x200,  # SizeOfRawData
        0x200,  # PointerToRawData
        0,
        0,
        0,
        0,
        text_characteristics,
    )
    sec2_hdr = struct.pack(
        "<8sIIIIIIHHI",
        section_names[1][:8].ljust(8, b"\x00"),
        0x200,  # VirtualSize
        0x2000,  # VirtualAddress
        0x200,  # SizeOfRawData
        0x400,  # PointerToRawData
        0,
        0,
        0,
        0,
        0xC0000040,  # INITIALIZED_DATA | READ | WRITE
    )

    headers = bytes(dos_header) + b"PE\x00\x00" + file_header + opt_header + data_directories + sec1_hdr + sec2_hdr
    assert len(headers) <= 0x200
    headers_padded = headers.ljust(0x200, b"\x00")

    text_body = (text_payload or (b"\x90" * 512))[:512].ljust(512, b"\x00")
    data_default = (
        b"Hello TriageLens benign fixture https://example.com 192.168.1.10 "
        b"HKEY_LOCAL_MACHINE\\Software\\Demo notepad.exe\x00"
    )
    data_body = (data_payload or data_default)[:512].ljust(512, b"\x00")
    return headers_padded + text_body + data_body


def test_entropy_and_histogram_properties() -> None:
    assert shannon_entropy(b"") == 0.0
    assert shannon_entropy(b"\x00" * 1024) == 0.0
    uniform = bytes(range(256)) * 4
    assert shannon_entropy(uniform) == pytest.approx(8.0, abs=1e-6)

    hist = coarse_byte_histogram(uniform, num_bins=16)
    assert len(hist) == 16
    assert sum(hist) == pytest.approx(1.0, abs=1e-6)
    assert all(h == pytest.approx(1 / 16, abs=1e-6) for h in hist)


def test_embedded_pe_detection() -> None:
    mini_pe = build_minimal_synthetic_pe()
    assert contains_embedded_pe(b"padding" + mini_pe)
    assert not contains_embedded_pe(b"just plain benign text data" * 10)


def test_string_feature_extraction() -> None:
    sample = (
        b"Visit https://example.org/docs and connect 10.0.0.1 "
        b"HKLM\\Software\\Microsoft\\Windows test.dll"
    )
    res = extract_string_features(sample)
    assert res.features["ascii_string_count"] >= 1
    assert res.features["url_string_count"] >= 1
    assert res.features["ip_string_count"] >= 1
    assert res.features["registry_string_count"] >= 1
    assert res.features["executable_string_count"] >= 1


def test_extract_features_on_synthetic_pe(tmp_path: Path) -> None:
    pe_path = tmp_path / "synthetic_benign.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())

    safety = validate_pe_file(pe_path)
    assert safety.is_valid_pe

    result = extract_pe_features(pe_path)
    feats = result.features

    # Verify key ClaMP-aligned features match expected values
    assert feats["e_cblp"] == 144.0
    assert feats["e_lfanew"] == 128.0
    assert feats["NumberOfSections"] == 2.0
    assert feats["CreationYear"] == 1.0
    assert feats["FH_char1"] == 1.0  # EXECUTABLE_IMAGE
    assert feats["FH_char7"] == 1.0  # 32BIT_MACHINE
    assert feats["FH_char12"] == 0.0  # Not a DLL
    assert feats["ImageBase"] == 1.0
    assert feats["SizeOfImage"] == 1.0
    assert feats["SizeOfHeaders"] == 1.0
    assert feats["LoaderFlags"] == 1.0
    assert feats["OH_DLLchar0"] == 1.0  # DYNAMIC_BASE
    assert feats["OH_DLLchar2"] == 1.0  # NX_COMPAT
    assert feats["OH_DLLchar7"] == 1.0  # TERMINAL_SERVER_AWARE
    assert feats["non_sus_sections"] == 2.0
    assert feats["sus_sections"] == 0.0
    assert feats["filesize"] == float(pe_path.stat().st_size)
    assert 0.0 <= feats["E_file"] <= 8.0

    # Verify all extracted features are finite floats
    assert all(isinstance(v, float) for v in feats.values())
    assert result.facts["architecture"] == "PE32 (32-bit)"
    assert len(result.facts["sections"]) == 2
    assert result.facts["strings_summary"]["url_count"] >= 1


def test_packer_heuristic_flags_upx_and_high_entropy(tmp_path: Path) -> None:
    rng_bytes = os.urandom(512)
    packed_like = build_minimal_synthetic_pe(
        section_names=(b"UPX0\x00\x00\x00\x00", b"UPX1\x00\x00\x00\x00"),
        text_payload=rng_bytes,
        text_characteristics=0xE0000020,  # EXECUTE | WRITE | READ (RWX)
    )
    pe_path = tmp_path / "synthetic_upx_like.exe"
    pe_path.write_bytes(packed_like)

    result = extract_pe_features(pe_path)
    assert result.packer_suspicion_score >= 0.60
    assert result.features["sus_sections"] == 2.0
    assert result.features["rwx_section_count"] == 1.0


def test_malformed_pe_returns_partial_features_without_crashing(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.exe"
    corrupt.write_bytes(b"MZ" + b"\x00" * 58 + struct.pack("<I", 0x80) + b"\x00" * 64 + b"PE\x00\x00" + b"\xff" * 40)

    result = extract_pe_features(corrupt)
    assert isinstance(result.features, dict)
    assert result.features["filesize"] == float(corrupt.stat().st_size)
    assert len(result.parse_warnings) >= 1


def test_extract_features_on_benign_windows_system_file() -> None:
    """Read-only smoke test on a known-benign Windows system executable if present."""
    candidates = [
        Path(r"C:\Windows\System32\notepad.exe"),
        Path(r"C:\Windows\System32\cmd.exe"),
        Path(r"C:\Windows\System32\hostname.exe"),
    ]
    system_pe = next((p for p in candidates if p.exists()), None)
    if system_pe is None:
        pytest.skip("No benign Windows system PE available on this platform.")

    safety = validate_pe_file(system_pe)
    assert safety.is_valid_pe

    result = extract_pe_features(system_pe)
    assert result.features["NumberOfSections"] >= 1
    assert result.features["filesize"] > 0
    assert result.features["imported_dll_count"] >= 1
    assert result.extraction_time_ms < 3000.0
