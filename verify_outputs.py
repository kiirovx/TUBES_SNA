#!/usr/bin/env python
"""Quality gate: periksa kelengkapan dan konsistensi artefak hasil pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src import config
from src.utils import load_json

REQUIRED_FILES = [
    config.DATA_PROCESSED / "edges_amazon0302.csv",
    config.DATA_PROCESSED / "node_map.csv",
    config.DATA_PROCESSED / "metadata.csv",
    config.DATA_PROCESSED / "ground_truth.csv",
    config.TABLES / "topology_summary.json",
    config.TABLES / "centrality_scores.csv",
    config.TABLES / "communities_amazon0302.csv",
    config.TABLES / "diffusion_curves.csv",
    config.TABLES / "community_summary.json",
    config.GEPHI / "node_attributes.csv",
    config.GEPHI / "focus_subgraph.gexf",
    config.REPORTS / "laporan_progress_tahap2.md",
]


def main() -> int:
    failures: list[str] = []
    for path in REQUIRED_FILES:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"Missing/empty: {path.relative_to(config.ROOT)}")

    if not failures:
        edges = pd.read_csv(config.DATA_PROCESSED / "edges_amazon0302.csv")
        scores = pd.read_csv(config.TABLES / "centrality_scores.csv")
        communities = pd.read_csv(config.TABLES / "communities_amazon0302.csv")
        if len(edges) == 0 or len(scores) != len(communities):
            failures.append("Inconsistent row counts across artifacts")
        topology = load_json(config.TABLES / "topology_summary.json")
        if topology["nodes"] != len(scores):
            failures.append("Topology node count != centrality rows")
        if topology["edges"] != len(edges):
            failures.append("Topology edge count != cleaned edge list rows")
        print(
            f"OK: {topology['nodes']:,} node, {topology['edges']:,} edge, "
            f"{len(communities):,} baris komunitas, "
            f"{len(list(config.FIGURES.glob('*.png')))} gambar."
        )

    for failure in failures:
        print("FAIL:", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
