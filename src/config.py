"""Konfigurasi pusat pipeline. Semua path relatif terhadap root proyek."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
GEPHI = OUTPUTS / "gephi"
TABLES = OUTPUTS / "tables"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"

for directory in (
    DATA_RAW,
    DATA_PROCESSED,
    FIGURES,
    GEPHI,
    TABLES,
    REPORTS,
    LOGS,
):
    directory.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://snap.stanford.edu/data"
DATASETS: dict[str, dict[str, object]] = {
    "amazon0302": {
        "url": f"{BASE_URL}/amazon0302.txt.gz",
        "filename": "amazon0302.txt.gz",
        "expected_bytes": 4_664_334,
        "description": "Jaringan co-purchase Amazon Maret 2003 (berarah)",
    },
    "com_amazon_graph": {
        "url": f"{BASE_URL}/bigdata/communities/com-amazon.ungraph.txt.gz",
        "filename": "com-amazon.ungraph.txt.gz",
        "expected_bytes": 4_501_435,
        "description": "Jaringan co-purchase Amazon + ground-truth (tidak berarah)",
    },
    "com_amazon_communities": {
        "url": f"{BASE_URL}/bigdata/communities/com-amazon.top5000.cmty.txt.gz",
        "filename": "com-amazon.top5000.cmty.txt.gz",
        "expected_bytes": None,
        "description": "Top-5000 komunitas ground-truth kategori produk Amazon",
    },
    "amazon_meta": {
        "url": f"{BASE_URL}/bigdata/amazon/amazon-meta.txt.gz",
        "filename": "amazon-meta.txt.gz",
        "expected_bytes": 210_807_517,
        "description": "Metadata 548.552 produk (salesrank, rating, kategori)",
    },
}

# --- Parameter analisis (dapat diubah lewat CLI) ---
RANDOM_SEED = 42
LCC_MIN_NODES = 3
# Approksimasi metrik mahal pada graf ~260k node:
PATH_PIVOTS = 64            # sumber BFS untuk estimasi closeness / effective diameter
BETWEENNESS_CUTOFF = 3      # panjang lintasan maksimum pada betweenness igraph (~66 detik)
BETWEENNESS_MAX_NODES = 5000  # fallback: betweenness pada subgraph inti
CENTRALITY_TOP_N = 25
DIFFUSION_SEEDS = 10
DIFFUSION_TRIALS = 20
DIFFUSION_PROB = 0.05
VIS_NODE_LIMIT = 350       # batas node untuk visualisasi layout paksa
GEPHI_GEXF_NODES = 2000    # subgraph fokus untuk ekspor GEXF
GIRVAN_NEWMAN_MAX_NODES = 2000  # GN penuh tidak feasible; pakai subgraph inti (~6 detik)
