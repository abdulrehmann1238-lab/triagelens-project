"""Tests for safety guardrails (FR-S1 through FR-S5)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from triagelens.safety import (
    SAFETY_DISCLAIMER,
    compute_file_hashes,
    managed_temp_sample,
    read_file_bytes_safely,
    sanitize_filename,
    validate_pe_file,
)


def test_rejects_missing_file(tmp_path: Path) -> None:
    result = validate_pe_file(tmp_path / "does_not_exist.exe")
    assert not result.is_valid_pe
    assert "does not exist" in result.reason.lower()


def test_rejects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.exe"
    empty.write_bytes(b"")
    result = validate_pe_file(empty)
    assert not result.is_valid_pe
    assert "empty" in result.reason.lower()


def test_rejects_non_pe_file(tmp_path: Path) -> None:
    txt = tmp_path / "hello.txt"
    txt.write_text("This is definitely not a PE executable.", encoding="utf-8")
    result = validate_pe_file(txt)
    assert not result.is_valid_pe
    assert "mz" in result.reason.lower()


def test_rejects_corrupted_mz_only_file(tmp_path: Path) -> None:
    bad = tmp_path / "fake.exe"
    bad.write_bytes(b"MZ" + b"\x00" * 100)
    result = validate_pe_file(bad)
    assert not result.is_valid_pe
    assert "not a valid pe" in result.reason.lower()


def test_rejects_oversize_file(tmp_path: Path) -> None:
    big = tmp_path / "big.exe"
    big.write_bytes(b"MZ" + b"\x00" * 2048)
    result = validate_pe_file(big, max_size_bytes=1024)
    assert not result.is_valid_pe
    assert "exceeds safety limit" in result.reason.lower()

    with pytest.raises(ValueError, match="exceeds the safety size limit"):
        read_file_bytes_safely(big, max_size_bytes=1024)


def test_managed_temp_sample_uses_bin_and_deletes_after_use() -> None:
    payload = b"MZ" + b"\x00" * 128
    saved_path: Path | None = None
    with managed_temp_sample(payload) as tmp_sample:
        saved_path = tmp_sample
        assert tmp_sample.exists()
        assert tmp_sample.suffix == ".bin"
        assert tmp_sample.read_bytes() == payload

    assert saved_path is not None
    assert not saved_path.exists()
    assert not saved_path.parent.exists()


def test_managed_temp_sample_deletes_on_exception() -> None:
    saved_path: Path | None = None
    with pytest.raises(RuntimeError):
        with managed_temp_sample(b"MZ1234") as tmp_sample:
            saved_path = tmp_sample
            raise RuntimeError("Simulated analysis error")

    assert saved_path is not None
    assert not saved_path.exists()


def test_sanitize_filename_and_hashes(tmp_path: Path) -> None:
    assert sanitize_filename("../../evil/file name (1).exe") == "file_name__1_.exe"
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"triagelens")
    sha256, md5 = compute_file_hashes(sample)
    assert len(sha256) == 64
    assert len(md5) == 32
    assert "static analysis only" in SAFETY_DISCLAIMER.lower()


def test_no_dangerous_execution_calls_in_package() -> None:
    """Static AST check verifying no package module calls exec/eval/ctypes/subprocess on samples."""
    pkg_dir = Path(__file__).resolve().parent.parent / "src" / "triagelens"
    forbidden_calls = {"exec", "eval", "compile", "__import__"}
    forbidden_imports = {"subprocess", "ctypes", "importlib"}

    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"Forbidden call {node.func.id} in {py_file}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, (
                        f"Forbidden import {alias.name} in {py_file}"
                    )
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, (
                    f"Forbidden import from {node.module} in {py_file}"
                )
