#!/usr/bin/env python
"""Entry point CLI untuk pipeline analisis jaringan co-purchase Amazon SNAP.

Contoh:
    python run_analysis.py all
    python run_analysis.py --stage topology --stage centrality
    python run_analysis.py --stage preprocess --force-download
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from src import config
from src.centrality import run_centrality
from src.connectivity import run_connectivity
from src.connectivity_plot import plot_connectivity
from src.communities import run_communities
from src.diffusion import run_diffusion
from src.download import download_all
from src.preprocess import run_preprocess
from src.report import run_report
from src.topology import run_topology
from src.utils import dump_json, load_json, log
from src.visualization import run_visualization

STAGES = (
    "download",
    "preprocess",
    "topology",
    "centrality",
    "communities",
    "diffusion",
    "connectivity",
    "visualization",
    "report",
)


def aggregate_results() -> None:
    """Gabungkan seluruh ringkasan menjadi satu hasil JSON."""
    payload: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "Analisis Jejaring Co-Purchase Amazon (SNAP)",
    }
    sources = {
        "preprocessing": config.DATA_PROCESSED / "preprocess_stats.json",
        "topology": config.TABLES / "topology_summary.json",
        "centrality": config.TABLES / "centrality_summary.json",
        "communities": config.TABLES / "community_summary.json",
        "diffusion": config.TABLES / "diffusion_summary.json",
        "visualization": config.TABLES / "visualization_manifest.json",
    }
    for name, path in sources.items():
        if path.exists():
            payload[name] = load_json(path)
    dump_json(config.OUTPUTS / "results.json", payload)
    log.info("Hasil gabungan: %s", config.OUTPUTS / "results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        action="append",
        choices=STAGES,
        help="Tahap yang dijalankan (dapat diulang). Default: semua.",
    )
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--betweenness-strategy",
        choices=("cutoff", "core"),
        default="cutoff",
        help="Strategi aproksimasi betweenness.",
    )
    parser.add_argument("--pivots", type=int, default=config.PATH_PIVOTS)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Untuk stage communities: ulangi hanya validasi ground-truth.",
    )
    parser.add_argument("--no-aggregate", action="store_true")
    args = parser.parse_args()

    stages = args.stage or list(STAGES)
    log.info("Menjalankan tahap: %s", ", ".join(stages))

    for stage in stages:
        if stage == "download":
            download_all(force=args.force_download)
        elif stage == "preprocess":
            run_preprocess(force_download=args.force_download)
        elif stage == "topology":
            run_topology(pivots=args.pivots)
        elif stage == "centrality":
            run_centrality(
                betweenness_strategy=args.betweenness_strategy, pivots=args.pivots
            )
        elif stage == "communities":
            run_communities(validation_only=args.validation_only)
        elif stage == "diffusion":
            run_diffusion()
        elif stage == "connectivity":
            run_connectivity()
            plot_connectivity()
        elif stage == "visualization":
            run_visualization()
        elif stage == "report":
            run_report()

    if not args.no_aggregate:
        aggregate_results()
    log.info("Pipeline selesai.")


if __name__ == "__main__":
    main()
