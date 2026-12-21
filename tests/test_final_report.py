"""Laporan finalisasi Tahap 3 harus memuat diskusi hasil dan keterbatasan."""

from src.final_report import build_final_report


def test_final_report_has_required_sections():
    text = build_final_report()
    required = [
        "## 4. Diskusi hasil",
        "## 5. Keterbatasan analisis",
        "Girvan-Newman",
        "2.000 node",
        "singleton",
        "6.878 bridge",
        "Pekan 16",
    ]
    for item in required:
        assert item in text, item
