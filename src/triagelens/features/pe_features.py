"""Static PE feature extractor built on ``pefile``.

This module extracts TWO complementary sets of features in one safe binary pass:
1. **ClaMP-aligned features**: Exact column names and encodings used by the public
   ``ClaMP_Integrated-5184.csv`` dataset (DOS header, COFF File Header flags,
   Optional Header fields & DLL characteristic flags, section entropy/naming counts,
   file size, file entropy, and version resource flag) so the trained ML model
   operates on identically defined live features.
2. **Extended triage features & human-readable facts**: Full section table,
   imports/exports, curated API capability indicators, resources (including embedded
   PE magic check), coarse byte histogram, string indicators, and a transparent
   heuristic ``packer_suspicion_score`` (0.0 to 1.0) for analyst inspection and
   triage scoring.

Safety guarantee:
    Files are read strictly in binary mode. Malformed PE structures are caught and
    recorded in ``parse_warnings`` rather than crashing the pipeline.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pefile

from triagelens.features.entropy import (
    coarse_byte_histogram,
    contains_embedded_pe,
    shannon_entropy,
)
from triagelens.features.strings_features import extract_string_features
from triagelens.safety import compute_file_hashes, read_file_bytes_safely, sanitize_filename

logger = logging.getLogger(__name__)

# ClaMP standard section whitelist (Kumar et al., 2016).
# Sections outside this set increment ``sus_sections``; inside increment ``non_sus_sections``.
CLAMP_STANDARD_SECTIONS = frozenset(
    {".text", ".data", ".rdata", ".idata", ".edata", ".rsrc", ".bss", ".crt", ".tls"}
)

# Broader modern PE standard section names (used for analyst-facing unusual-section counts).
MODERN_STANDARD_SECTIONS = CLAMP_STANDARD_SECTIONS | {
    ".reloc",
    ".pdata",
    ".xdata",
    ".didat",
    ".gfids",
    ".00cfg",
    ".rsrc",
    "code",
    "data",
    "bss",
}

# Well-known packer / protector section name prefixes (case-insensitive).
KNOWN_PACKER_SECTION_PREFIXES = (
    "upx",
    ".aspack",
    ".adata",
    ".nsp",
    ".mpress",
    ".petite",
    ".packed",
    ".themida",
    ".vmp",
    ".enigma",
    ".fsg",
    ".mew",
    ".pecompact",
    "pec1",
    "pec2",
    ".yoda",
)

# ClaMP FileHeader.Characteristics 15-bit mapping (skips reserved bit 0x0040).
CLAMP_FH_CHAR_MASKS: tuple[int, ...] = (
    0x0001,  # FH_char0:  IMAGE_FILE_RELOCS_STRIPPED
    0x0002,  # FH_char1:  IMAGE_FILE_EXECUTABLE_IMAGE
    0x0004,  # FH_char2:  IMAGE_FILE_LINE_NUMS_STRIPPED
    0x0008,  # FH_char3:  IMAGE_FILE_LOCAL_SYMS_STRIPPED
    0x0010,  # FH_char4:  IMAGE_FILE_AGGRESIVE_WS_TRIM
    0x0020,  # FH_char5:  IMAGE_FILE_LARGE_ADDRESS_AWARE
    0x0080,  # FH_char6:  IMAGE_FILE_BYTES_REVERSED_LO
    0x0100,  # FH_char7:  IMAGE_FILE_32BIT_MACHINE
    0x0200,  # FH_char8:  IMAGE_FILE_DEBUG_STRIPPED
    0x0400,  # FH_char9:  IMAGE_FILE_REMOVABLE_RUN_FROM_SWAP
    0x0800,  # FH_char10: IMAGE_FILE_NET_RUN_FROM_SWAP
    0x1000,  # FH_char11: IMAGE_FILE_SYSTEM
    0x2000,  # FH_char12: IMAGE_FILE_DLL
    0x4000,  # FH_char13: IMAGE_FILE_UP_SYSTEM_ONLY
    0x8000,  # FH_char14: IMAGE_FILE_BYTES_REVERSED_HI
)

# ClaMP OptionalHeader.DllCharacteristics 11-bit mapping.
CLAMP_OH_DLLCHAR_MASKS: tuple[int, ...] = (
    0x0040,  # OH_DLLchar0:  DYNAMIC_BASE (ASLR)
    0x0080,  # OH_DLLchar1:  FORCE_INTEGRITY
    0x0100,  # OH_DLLchar2:  NX_COMPAT (DEP)
    0x0200,  # OH_DLLchar3:  NO_ISOLATION
    0x0400,  # OH_DLLchar4:  NO_SEH
    0x0800,  # OH_DLLchar5:  NO_BIND
    0x2000,  # OH_DLLchar6:  WDM_DRIVER
    0x8000,  # OH_DLLchar7:  TERMINAL_SERVER_AWARE
    0x0020,  # OH_DLLchar8:  HIGH_ENTROPY_VA
    0x1000,  # OH_DLLchar9:  APPCONTAINER
    0x4000,  # OH_DLLchar10: GUARD_CF
)

# Standard PE ImageBase values accepted by ClaMP's binary ImageBase indicator.
STANDARD_IMAGE_BASES = frozenset(
    {0x00010000, 0x00400000, 0x10000000, 0x140000000, 0x180000000}
)

# Human-readable subsystem names
SUBSYSTEM_NAMES: dict[int, str] = {
    0: "Unknown",
    1: "Native (Driver)",
    2: "Windows GUI",
    3: "Windows Console (CUI)",
    5: "OS/2 CUI",
    7: "POSIX CUI",
    9: "Windows CE GUI",
    10: "EFI Application",
    11: "EFI Boot Service Driver",
    12: "EFI Runtime Driver",
    14: "Xbox",
    16: "Windows Boot Application",
}

# Curated, documented API keyword groups (indicators only — NEVER proof of malice).
API_INDICATOR_GROUPS: dict[str, tuple[str, ...]] = {
    "network": (
        "InternetOpen",
        "InternetOpenUrl",
        "InternetConnect",
        "HttpOpenRequest",
        "HttpSendRequest",
        "URLDownloadToFile",
        "WinHttpOpen",
        "WinHttpConnect",
        "WSAStartup",
        "connect",
        "send",
        "recv",
        "getaddrinfo",
        "socket",
    ),
    "injection": (
        "VirtualAllocEx",
        "WriteProcessMemory",
        "CreateRemoteThread",
        "NtCreateThreadEx",
        "QueueUserAPC",
        "SetThreadContext",
        "ResumeThread",
        "NtUnmapViewOfSection",
        "OpenProcess",
        "VirtualProtectEx",
    ),
    "registry": (
        "RegOpenKey",
        "RegCreateKey",
        "RegSetValue",
        "RegDeleteKey",
        "RegDeleteValue",
        "RegQueryValue",
        "RegEnumKey",
    ),
    "file": (
        "CreateFile",
        "WriteFile",
        "ReadFile",
        "DeleteFile",
        "CopyFile",
        "MoveFile",
        "FindFirstFile",
        "SetFileAttributes",
        "ShellExecute",
    ),
    "crypto": (
        "CryptAcquireContext",
        "CryptEncrypt",
        "CryptDecrypt",
        "CryptGenKey",
        "CryptImportKey",
        "CryptDeriveKey",
        "BCryptEncrypt",
        "BCryptDecrypt",
        "BCryptGenerateSymmetricKey",
    ),
    "antidebug": (
        "IsDebuggerPresent",
        "CheckRemoteDebuggerPresent",
        "NtQueryInformationProcess",
        "OutputDebugString",
        "GetTickCount",
        "QueryPerformanceCounter",
        "FindWindow",
    ),
}

# Dynamic-loader APIs commonly seen as the sole imports in packed stubs
DYNAMIC_LOADER_APIS = frozenset(
    {"loadlibrarya", "loadlibraryw", "loadlibraryexa", "loadlibraryexw", "getprocaddress"}
)

# Section characteristic flags
IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_WRITE = 0x80000000
IMAGE_SCN_MEM_READ = 0x40000000


@dataclass
class PEExtractionResult:
    """Container for numeric ML/triage features and analyst-facing PE facts."""

    features: dict[str, float]
    facts: dict[str, Any]
    packer_suspicion_score: float
    packer_reasons: list[str] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)
    extraction_time_ms: float = 0.0


def _decode_section_name(raw_name: bytes) -> str:
    """Decode an 8-byte PE section name safely, stripping trailing NUL bytes."""
    return raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _compute_packer_suspicion(
    section_records: list[dict[str, Any]],
    file_entropy: float,
    imported_func_names: list[str],
    imported_dll_count: int,
) -> tuple[float, list[str]]:
    """Compute a transparent, rule-of-thumb ``packer_suspicion_score`` in [0.0, 1.0].

    Additive heuristic components (capped at 1.0):
    - +0.40: Known packer section name prefix (e.g., UPX0, UPX1, .aspack, .vmp).
    - +0.25: Any executable section has Shannon entropy >= 7.0 (or +0.15 if >= 6.8).
    - +0.15: Whole-file Shannon entropy >= 7.2.
    - +0.20: Executable + writable (RWX) section detected.
    - +0.20: Very few imports (<= 15 functions) while importing LoadLibrary/GetProcAddress
             (typical of unpacker stubs that resolve APIs dynamically at runtime).
    - +0.10: Any section has RawSize == 0 while VirtualSize > 4096 (unpacked in memory).
    """
    score = 0.0
    reasons: list[str] = []

    # 1. Known packer section names
    packer_named = [
        sec["name"]
        for sec in section_records
        if any(sec["name"].lower().startswith(pref) for pref in KNOWN_PACKER_SECTION_PREFIXES)
    ]
    if packer_named:
        score += 0.40
        reasons.append(f"Known packer section name(s) found: {', '.join(packer_named)} (+0.40)")

    # 2. High-entropy executable section
    exec_entropies = [sec["entropy"] for sec in section_records if sec["is_executable"]]
    max_exec_ent = max(exec_entropies) if exec_entropies else 0.0
    if max_exec_ent >= 7.0:
        score += 0.25
        reasons.append(f"High-entropy executable section ({max_exec_ent:.2f} >= 7.00) (+0.25)")
    elif max_exec_ent >= 6.8:
        score += 0.15
        reasons.append(f"Elevated executable section entropy ({max_exec_ent:.2f} >= 6.80) (+0.15)")

    # 3. High whole-file entropy
    if file_entropy >= 7.2:
        score += 0.15
        reasons.append(f"High overall file entropy ({file_entropy:.2f} >= 7.20) (+0.15)")

    # 4. RWX section (executable and writable)
    rwx_names = [
        sec["name"] for sec in section_records if sec["is_executable"] and sec["is_writable"]
    ]
    if rwx_names:
        score += 0.20
        reasons.append(f"Writable + executable (RWX) section(s): {', '.join(rwx_names)} (+0.20)")

    # 5. Sparse imports with dynamic loader stub
    lower_funcs = {fn.lower() for fn in imported_func_names}
    has_dynamic_loader = bool(lower_funcs & DYNAMIC_LOADER_APIS)
    if imported_dll_count > 0 and len(imported_func_names) <= 15 and has_dynamic_loader:
        score += 0.20
        reasons.append(
            f"Minimal import table ({len(imported_func_names)} functions) with "
            "LoadLibrary/GetProcAddress (+0.20)"
        )

    # 6. Zero raw-size section with large virtual size
    zero_raw = [
        sec["name"]
        for sec in section_records
        if sec["raw_size"] == 0 and sec["virtual_size"] > 4096
    ]
    if zero_raw:
        score += 0.10
        reasons.append(
            f"Section(s) with zero raw size and large virtual size: {', '.join(zero_raw)} (+0.10)"
        )

    final_score = round(min(1.0, score), 4)
    if not reasons:
        reasons.append("No strong static packing indicators observed (0.00).")
    return final_score, reasons


def extract_pe_features(
    file_path: Path | str,
    max_file_size_bytes: int = 50 * 1024 * 1024,
    max_string_scan_bytes: int = 2_097_152,
    display_name: str | None = None,
) -> PEExtractionResult:
    """Statically extract ClaMP-aligned and extended features from a Windows PE file.

    Never executes or loads the file. Always returns partial features and
    ``parse_warnings`` if the PE structure is malformed or truncated.
    """
    t0 = time.perf_counter()
    path = Path(file_path)
    warnings: list[str] = []
    features: dict[str, float] = {}

    raw_bytes = read_file_bytes_safely(path, max_size_bytes=max_file_size_bytes)
    file_size = len(raw_bytes)
    sha256, md5 = compute_file_hashes(path)
    overall_entropy = shannon_entropy(raw_bytes)
    byte_hist = coarse_byte_histogram(raw_bytes, num_bins=16)

    # Whole-file features
    features["filesize"] = float(file_size)
    features["E_file"] = float(overall_entropy)
    for idx, val in enumerate(byte_hist):
        features[f"byte_hist_bin_{idx}"] = float(val)

    # String features (bounded for speed)
    str_res = extract_string_features(raw_bytes, max_scan_bytes=max_string_scan_bytes)
    features.update(str_res.features)

    # Parse PE structures safely from raw bytes (no file locking, strictly in-memory)
    pe: pefile.PE | None = None
    try:
        pe = pefile.PE(data=raw_bytes, fast_load=False)
    except pefile.PEFormatError as exc:
        warnings.append(f"PE format error during full parse: {exc}")
        try:
            pe = pefile.PE(data=raw_bytes, fast_load=True)
            warnings.append("Fell back to fast_load PE header parsing (partial features only).")
        except Exception as exc2:
            warnings.append(f"Fallback PE fast_load also failed: {exc2}")
            pe = None
    except Exception as exc:
        warnings.append(f"Unexpected PE parsing error: {exc}")
        pe = None

    # Default placeholders for facts
    section_records: list[dict[str, Any]] = []
    imported_dlls: list[str] = []
    imported_func_names: list[str] = []
    matched_api_indicators: dict[str, list[str]] = {k: [] for k in API_INDICATOR_GROUPS}
    export_names: list[str] = []
    resource_count = 0
    resource_entropies: list[float] = []
    has_embedded_pe = False
    has_fileinfo = 0
    compile_timestamp_iso = "Unknown"
    pe_arch = "Unknown"
    subsystem_name = "Unknown"
    checksum_mismatch = 0.0

    if pe is not None:
        try:
            # --- 1. DOS Header ---
            dos = getattr(pe, "DOS_HEADER", None)
            if dos is not None:
                for col in ("e_cblp", "e_cp", "e_cparhdr", "e_maxalloc", "e_sp", "e_lfanew"):
                    features[col] = float(getattr(dos, col, 0))
            else:
                warnings.append("Missing DOS_HEADER structure.")

            # --- 2. COFF File Header ---
            fh = getattr(pe, "FILE_HEADER", None)
            if fh is not None:
                num_sections = int(getattr(fh, "NumberOfSections", 0))
                features["NumberOfSections"] = float(num_sections)
                features["machine"] = float(getattr(fh, "Machine", 0))

                ts = int(getattr(fh, "TimeDateStamp", 0))
                features["timestamp"] = float(ts)
                current_year = datetime.now(timezone.utc).year
                try:
                    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                    compile_timestamp_iso = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                    features["CreationYear"] = 1.0 if 1980 <= dt.year <= current_year else 0.0
                except (OSError, OverflowError, ValueError):
                    compile_timestamp_iso = f"Invalid ({ts})"
                    features["CreationYear"] = 0.0
                    warnings.append(f"Invalid TimeDateStamp value: {ts}")

                fh_chars = int(getattr(fh, "Characteristics", 0))
                features["raw_characteristics"] = float(fh_chars)
                for i, mask in enumerate(CLAMP_FH_CHAR_MASKS):
                    features[f"FH_char{i}"] = 1.0 if (fh_chars & mask) else 0.0
            else:
                warnings.append("Missing FILE_HEADER structure.")

            # --- 3. Optional Header ---
            oh = getattr(pe, "OPTIONAL_HEADER", None)
            if oh is not None:
                magic = int(getattr(oh, "Magic", 0))
                pe_arch = "PE32+ (64-bit)" if magic == 0x20B else (
                    "PE32 (32-bit)" if magic == 0x10B else f"Unknown (0x{magic:x})"
                )

                raw_numeric_oh = (
                    "MajorLinkerVersion",
                    "MinorLinkerVersion",
                    "SizeOfCode",
                    "SizeOfInitializedData",
                    "SizeOfUninitializedData",
                    "AddressOfEntryPoint",
                    "BaseOfCode",
                    "BaseOfData",
                    "MajorOperatingSystemVersion",
                    "MinorOperatingSystemVersion",
                    "MajorImageVersion",
                    "MinorImageVersion",
                    "MajorSubsystemVersion",
                    "MinorSubsystemVersion",
                    "CheckSum",
                    "Subsystem",
                    "SizeOfStackReserve",
                    "SizeOfStackCommit",
                    "SizeOfHeapReserve",
                    "SizeOfHeapCommit",
                )
                for col in raw_numeric_oh:
                    features[col] = float(getattr(oh, col, 0))

                subsystem_val = int(getattr(oh, "Subsystem", 0))
                subsystem_name = SUBSYSTEM_NAMES.get(subsystem_val, f"Subsystem {subsystem_val}")

                # ClaMP binary-encoded Optional Header checks
                raw_image_base = int(getattr(oh, "ImageBase", 0))
                raw_sec_align = int(getattr(oh, "SectionAlignment", 0))
                raw_file_align = int(getattr(oh, "FileAlignment", 0))
                raw_size_image = int(getattr(oh, "SizeOfImage", 0))
                raw_size_headers = int(getattr(oh, "SizeOfHeaders", 0))
                raw_loader_flags = int(getattr(oh, "LoaderFlags", 0))

                features["raw_image_base"] = float(raw_image_base)
                features["raw_size_of_image"] = float(raw_size_image)
                features["raw_size_of_headers"] = float(raw_size_headers)

                features["ImageBase"] = (
                    1.0
                    if (raw_image_base % 65536 == 0 and raw_image_base in STANDARD_IMAGE_BASES)
                    else 0.0
                )
                features["SectionAlignment"] = (
                    1.0 if (raw_sec_align > 0 and raw_sec_align >= raw_file_align) else 0.0
                )
                features["FileAlignment"] = (
                    1.0
                    if (512 <= raw_file_align <= 65536 and _is_power_of_two(raw_file_align))
                    else 0.0
                )
                features["SizeOfImage"] = (
                    1.0
                    if (raw_sec_align > 0 and raw_size_image % raw_sec_align == 0)
                    else 0.0
                )
                features["SizeOfHeaders"] = (
                    1.0
                    if (raw_file_align > 0 and raw_size_headers % raw_file_align == 0)
                    else 0.0
                )
                features["LoaderFlags"] = 1.0 if raw_loader_flags == 0 else 0.0

                dll_chars = int(getattr(oh, "DllCharacteristics", 0))
                features["raw_dll_characteristics"] = float(dll_chars)
                for i, mask in enumerate(CLAMP_OH_DLLCHAR_MASKS):
                    features[f"OH_DLLchar{i}"] = 1.0 if (dll_chars & mask) else 0.0

                # Checksum mismatch (only meaningful if header CheckSum != 0)
                stored_cs = int(getattr(oh, "CheckSum", 0))
                try:
                    computed_cs = int(pe.generate_checksum())
                    if stored_cs != 0 and stored_cs != computed_cs:
                        checksum_mismatch = 1.0
                except Exception as exc:
                    warnings.append(f"Checksum verification failed: {exc}")
                features["checksum_mismatch"] = checksum_mismatch
            else:
                warnings.append("Missing OPTIONAL_HEADER structure.")

            # --- 4. Sections ---
            sus_sections = 0
            non_sus_sections = 0
            unusual_modern_sections = 0
            rwx_count = 0
            e_text = 0.0
            e_data = 0.0
            section_entropies: list[float] = []
            total_raw_size = 0
            total_virtual_size = 0
            entry_point = int(getattr(getattr(pe, "OPTIONAL_HEADER", None), "AddressOfEntryPoint", 0))
            ep_in_first = 0.0
            ep_in_last = 0.0

            sections = list(getattr(pe, "sections", []) or [])
            for idx, sec in enumerate(sections):
                try:
                    sec_name = _decode_section_name(sec.Name)
                    sec_lower = sec_name.lower()
                    sec_data = sec.get_data()
                    sec_ent = shannon_entropy(sec_data)
                    sec_chars = int(getattr(sec, "Characteristics", 0))
                    is_exec = bool(sec_chars & IMAGE_SCN_MEM_EXECUTE)
                    is_write = bool(sec_chars & IMAGE_SCN_MEM_WRITE)
                    is_read = bool(sec_chars & IMAGE_SCN_MEM_READ)
                    v_addr = int(getattr(sec, "VirtualAddress", 0))
                    v_size = int(getattr(sec, "Misc_VirtualSize", 0))
                    r_size = int(getattr(sec, "SizeOfRawData", 0))

                    section_entropies.append(sec_ent)
                    total_raw_size += r_size
                    total_virtual_size += v_size

                    if sec_lower in CLAMP_STANDARD_SECTIONS:
                        non_sus_sections += 1
                    else:
                        sus_sections += 1

                    if sec_lower not in MODERN_STANDARD_SECTIONS:
                        unusual_modern_sections += 1

                    if is_exec and is_write:
                        rwx_count += 1

                    if sec_lower == ".text" and e_text == 0.0:
                        e_text = sec_ent
                    if sec_lower == ".data" and e_data == 0.0:
                        e_data = sec_ent

                    if v_addr <= entry_point < (v_addr + max(v_size, r_size)):
                        if idx == 0:
                            ep_in_first = 1.0
                        if idx == len(sections) - 1:
                            ep_in_last = 1.0

                    perms = (
                        ("R" if is_read else "-")
                        + ("W" if is_write else "-")
                        + ("X" if is_exec else "-")
                    )
                    section_records.append(
                        {
                            "name": sec_name or "<empty>",
                            "virtual_address": hex(v_addr),
                            "virtual_size": v_size,
                            "raw_size": r_size,
                            "entropy": round(sec_ent, 4),
                            "permissions": perms,
                            "is_executable": is_exec,
                            "is_writable": is_write,
                        }
                    )
                except Exception as exc:
                    warnings.append(f"Failed to inspect section #{idx}: {exc}")

            features["sus_sections"] = float(sus_sections)
            features["non_sus_sections"] = float(non_sus_sections)
            features["E_text"] = float(e_text)
            features["E_data"] = float(e_data)
            features["section_entropy_min"] = float(min(section_entropies)) if section_entropies else 0.0
            features["section_entropy_mean"] = (
                float(sum(section_entropies) / len(section_entropies)) if section_entropies else 0.0
            )
            features["section_entropy_max"] = float(max(section_entropies)) if section_entropies else 0.0
            features["rwx_section_count"] = float(rwx_count)
            features["unusual_section_name_count"] = float(unusual_modern_sections)
            features["raw_to_virtual_size_ratio"] = (
                float(total_raw_size / total_virtual_size) if total_virtual_size > 0 else 0.0
            )
            features["ep_in_first_section"] = ep_in_first
            features["ep_in_last_section"] = ep_in_last

            # --- 5. Imports & Exports (extracted for display, facts, and packer score) ---
            try:
                if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
                    for entry in pe.DIRECTORY_ENTRY_IMPORT:
                        dll_name = (
                            entry.dll.decode("ascii", errors="replace")
                            if getattr(entry, "dll", None)
                            else "<unknown>"
                        )
                        imported_dlls.append(dll_name)
                        for imp in getattr(entry, "imports", []) or []:
                            if imp.name:
                                fn_name = imp.name.decode("ascii", errors="replace")
                                imported_func_names.append(fn_name)
                                fn_lower = fn_name.lower()
                                for grp, keywords in API_INDICATOR_GROUPS.items():
                                    for kw in keywords:
                                        if fn_lower.startswith(kw.lower()):
                                            if fn_name not in matched_api_indicators[grp]:
                                                matched_api_indicators[grp].append(fn_name)
                                            break
            except Exception as exc:
                warnings.append(f"Import table parsing warning: {exc}")

            try:
                if hasattr(pe, "DIRECTORY_ENTRY_EXPORT") and pe.DIRECTORY_ENTRY_EXPORT:
                    for sym in getattr(pe.DIRECTORY_ENTRY_EXPORT, "symbols", []) or []:
                        if sym.name:
                            export_names.append(sym.name.decode("ascii", errors="replace"))
            except Exception as exc:
                warnings.append(f"Export table parsing warning: {exc}")

            features["imported_dll_count"] = float(len(imported_dlls))
            features["imported_function_count"] = float(len(imported_func_names))
            features["export_count"] = float(len(export_names))
            for grp in API_INDICATOR_GROUPS:
                features[f"api_{grp}_count"] = float(len(matched_api_indicators[grp]))

            # --- 6. Resources & Version Info (fileinfo) ---
            try:
                if hasattr(pe, "FileInfo") and pe.FileInfo:
                    has_fileinfo = 1
                elif hasattr(pe, "VS_FIXEDFILEINFO") and pe.VS_FIXEDFILEINFO:
                    has_fileinfo = 1
            except Exception:
                has_fileinfo = 0
            features["fileinfo"] = float(has_fileinfo)

            try:
                if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
                    for res_type in pe.DIRECTORY_ENTRY_RESOURCE.entries:
                        if not hasattr(res_type, "directory"):
                            continue
                        for res_id in res_type.directory.entries:
                            if not hasattr(res_id, "directory"):
                                continue
                            for res_lang in res_id.directory.entries:
                                resource_count += 1
                                data_rva = res_lang.data.struct.OffsetToData
                                data_size = res_lang.data.struct.Size
                                if 0 < data_size <= 5_000_000:
                                    res_bytes = pe.get_data(data_rva, data_size)
                                    resource_entropies.append(shannon_entropy(res_bytes))
                                    if not has_embedded_pe and contains_embedded_pe(res_bytes):
                                        has_embedded_pe = True
            except Exception as exc:
                warnings.append(f"Resource parsing warning: {exc}")

            features["resource_count"] = float(resource_count)
            features["resource_entropy_mean"] = (
                float(sum(resource_entropies) / len(resource_entropies))
                if resource_entropies
                else 0.0
            )
            features["has_embedded_pe_in_resources"] = 1.0 if has_embedded_pe else 0.0

            # Capture any pefile-internal structural warnings (capped for readability)
            pe_warns = pe.get_warnings()
            if pe_warns:
                for w in pe_warns[:5]:
                    warnings.append(f"pefile: {w}")
                if len(pe_warns) > 5:
                    warnings.append(f"pefile: ... and {len(pe_warns) - 5} more structural warnings.")
        finally:
            pe.close()

    # --- 7. Packer Heuristic Score ---
    packer_score, packer_reasons = _compute_packer_suspicion(
        section_records=section_records,
        file_entropy=overall_entropy,
        imported_func_names=imported_func_names,
        imported_dll_count=len(imported_dlls),
    )
    features["packer_suspicion_score"] = float(packer_score)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    safe_name = sanitize_filename(display_name or path.name)

    facts: dict[str, Any] = {
        "filename": safe_name,
        "file_size_bytes": file_size,
        "sha256": sha256,
        "md5": md5,
        "architecture": pe_arch,
        "subsystem": subsystem_name,
        "compile_timestamp": compile_timestamp_iso,
        "overall_entropy": round(overall_entropy, 4),
        "checksum_mismatch": bool(checksum_mismatch),
        "has_version_info": bool(has_fileinfo),
        "sections": section_records,
        "imports_summary": {
            "dll_count": len(imported_dlls),
            "function_count": len(imported_func_names),
            "export_count": len(export_names),
            "dlls": imported_dlls[:30],
            "api_indicators": {k: v[:15] for k, v in matched_api_indicators.items() if v},
        },
        "resources_summary": {
            "count": resource_count,
            "mean_entropy": round(features.get("resource_entropy_mean", 0.0), 4),
            "has_embedded_pe": has_embedded_pe,
        },
        "strings_summary": {
            "ascii_count": int(features.get("ascii_string_count", 0)),
            "url_count": int(features.get("url_string_count", 0)),
            "ip_count": int(features.get("ip_string_count", 0)),
            "registry_count": int(features.get("registry_string_count", 0)),
            "executable_count": int(features.get("executable_string_count", 0)),
            "was_truncated": str_res.was_truncated,
            "sample_urls": str_res.sample_urls,
            "sample_ips": str_res.sample_ips,
            "sample_registry_paths": str_res.sample_registry_paths,
            "sample_executables": str_res.sample_executables,
        },
        "packer_suspicion_score": packer_score,
        "packer_reasons": packer_reasons,
    }

    return PEExtractionResult(
        features=features,
        facts=facts,
        packer_suspicion_score=packer_score,
        packer_reasons=packer_reasons,
        parse_warnings=warnings,
        extraction_time_ms=round(elapsed_ms, 2),
    )
