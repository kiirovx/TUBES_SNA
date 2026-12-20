"""Tests for the Girvan-Newman core comparison (Tahap 3)."""

import igraph as ig
import pytest

from src import config
from src.communities import girvan_newman_core
from src.preprocess import load_graph
from src.utils import load_json


def _toy_graph() -> ig.Graph:
    edges = [
        (0, 1), (1, 2), (2, 0),
        (3, 4), (4, 5), (5, 3), (0, 3),
        (6, 7), (7, 8), (8, 6),
        (9, 10), (10, 11), (11, 9), (6, 9),
    ]
    return ig.Graph(n=12, edges=edges, directed=False)


def test_core_size():
    graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
    result = girvan_newman_core(graph, max_nodes=config.GIRVAN_NEWMAN_MAX_NODES)
    assert result["nodes"] == 2000
    assert result["edges"] > 0


def test_modularity_is_optimal():
    graph = _toy_graph()
    result = girvan_newman_core(graph, max_nodes=12)
    alternative = graph.community_edge_betweenness(directed=False).as_clustering(n=2)
    alternative_q = float(graph.modularity(alternative.membership))
    assert result["modularity"] >= alternative_q - 1e-9


def test_existing_algorithms_unchanged():
    summary = load_json(config.TABLES / "community_summary.json")
    assert set(summary["amazon0302"]) >= {"louvain", "leiden", "lpa"}
    assert summary["amazon0302"]["louvain"]["modularity"] == pytest.approx(0.9010, abs=1e-4)
    assert summary["amazon0302"]["leiden"]["modularity"] == pytest.approx(0.9057, abs=1e-4)
    assert summary["amazon0302"]["lpa"]["modularity"] == pytest.approx(0.7367, abs=1e-4)
