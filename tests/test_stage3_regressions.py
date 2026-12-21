"""Regresi review akhir Tahap 3: null GN, kunci existing, singleton, notebook null-safe."""

from pathlib import Path

from src.communities import merge_gn_core, resolve_gn_core
from src.report import build_report


def test_validate_only_never_yields_null_gn():
    assert resolve_gn_core({}) == {}
    assert resolve_gn_core({"girvan_newman_core": None}) == {}
    payload = {"method": "gn", "modularity": 0.9}
    assert resolve_gn_core({"girvan_newman_core": payload}) == payload


def test_merge_preserves_existing_algorithms():
    previous = {
        "amazon0302": {"louvain": {"modularity": 0.9010},
                       "leiden": {"modularity": 0.9057},
                       "lpa": {"modularity": 0.7367}},
        "validation_com_amazon": {"louvain": {"nmi": 0.5550}},
    }
    merged = merge_gn_core(previous, {"modularity": 0.8989})
    assert set(merged) == set(previous) | {"girvan_newman_core"}
    assert merged["amazon0302"] == previous["amazon0302"]
    assert merged["validation_com_amazon"] == previous["validation_com_amazon"]
    assert merged["girvan_newman_core"]["modularity"] == 0.8989


def test_report_qualifies_singleton_communities():
    text = build_report()
    assert "singleton" in text


def test_notebook_builder_is_null_safe():
    source = Path("make_notebook.py").read_text(encoding="utf-8")
    assert 'comm.get("girvan_newman_core") or {}' in source
