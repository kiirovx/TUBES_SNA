"""Narasi finalisasi Tahap 3 harus menyebut Girvan-Newman dan Pekan 16."""

from pathlib import Path

from src.report import build_report


def test_report_uses_stage3_limitations():
    text = build_report()
    assert "Pekan 12–15" not in text
    assert "Diskusi hasil dan keterbatasan (Finalisasi Proyek — Pekan 16)" in text
    assert "Girvan-Newman" in text


def test_notebook_builder_mentions_stage3():
    source = Path("make_notebook.py").read_text(encoding="utf-8")
    assert "Finalisasi Proyek (Pekan 16)" in source
    assert "Girvan-Newman" in source
