"""Pra-pemrosesan: bersihkan edge, ambil komponen terbesar, dan gabungkan metadata."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

from . import config
from .download import download_all
from .utils import dump_json, log, timed

_ID_RE = re.compile(r"^Id:\s*(\d+)")
_ASIN_RE = re.compile(r"^ASIN:\s*(\S+)")
_TITLE_RE = re.compile(r"^\s*title:\s*(.*)$")
_GROUP_RE = re.compile(r"^\s*group:\s*(\S+)")
_RANK_RE = re.compile(r"^\s*salesrank:\s*(-?\d+)")
_REVIEWS_RE = re.compile(
    r"^\s*reviews:\s+total:\s*(\d+)\s+downloaded:\s*(\d+)\s+avg rating:\s*([\d.]+)"
)


def parse_edges(path: Path, directed: bool = False) -> tuple[list[tuple[int, int]], dict]:
    """Baca edge list SNAP; buang self-loop dan duplikat (mempertahankan urutan)."""
    seen: set[tuple[int, int]] = set()
    edges: list[tuple[int, int]] = []
    stats = {
        "raw_lines": 0,
        "comments": 0,
        "self_loops": 0,
        "duplicates": 0,
        "parsed_edges": 0,
    }
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stats["raw_lines"] += 1
            if not line.strip() or line[0] in "#@":
                stats["comments"] += 1
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                stats["self_loops"] += 1
                continue
            if not directed and u > v:
                u, v = v, u
            key = (u, v)
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            edges.append(key)
    stats["parsed_edges"] = len(edges)
    log.info(
        "Edge parse %s: %s edge, %s self-loop, %s duplikat dibuang",
        path.name,
        f"{len(edges):,}",
        f"{stats['self_loops']:,}",
        f"{stats['duplicates']:,}",
    )
    return edges, stats


def largest_component(edges: list[tuple[int, int]]) -> tuple[ig.Graph, ig.Graph]:
    """Kembalikan (graf penuh, LCC) beserta pemetaan vertex asli pada LCC."""
    graph = ig.Graph(edges=edges, directed=False)
    # Atribut vertex ikut tersalin saat subgraph dibuat; simpan ID asli di sini.
    graph.vs["original_id"] = list(range(graph.vcount()))
    components = graph.connected_components()
    largest = max(components, key=len)
    lcc = graph.subgraph(largest)
    original_ids = np.asarray(lcc.vs["original_id"], dtype=np.int64)
    log.info(
        "LCC: %s node dari %s node (%.2f%%), %s edge",
        f"{lcc.vcount():,}",
        f"{graph.vcount():,}",
        100 * lcc.vcount() / max(graph.vcount(), 1),
        f"{lcc.ecount():,}",
    )
    return graph, lcc


def save_edge_list(graph: ig.Graph, path: Path) -> None:
    """Tulis edge list CSV tanpa header (source,target) untuk Gephi & reload."""
    pairs = graph.get_edgelist()
    frame = pd.DataFrame(pairs, columns=["source", "target"], dtype=np.int32)
    frame.to_csv(path, index=False)
    log.info("Edge list tersimpan: %s", path.name)


def load_graph(path: Path) -> ig.Graph:
    """Muat edge list CSV menjadi graf igraph tidak berarah."""
    frame = pd.read_csv(path, dtype=np.int32)
    return ig.Graph(
        n=int(frame[["source", "target"]].to_numpy().max()) + 1,
        edges=frame[["source", "target"]].itertuples(index=False, name=None),
        directed=False,
    )


def parse_metadata(path: Path) -> pd.DataFrame:
    """Streaming parse metadata (gzip ~210 MB) tanpa mengekstrak seluruh isi."""
    records: list[dict] = []
    current: dict | None = None

    def flush() -> None:
        if current is not None:
            records.append(current)

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = _ID_RE.match(line)
            if match:
                flush()
                current = {
                    "product_id": int(match.group(1)),
                    "asin": None,
                    "title": None,
                    "group": None,
                    "salesrank": np.nan,
                    "avg_rating": np.nan,
                    "n_reviews": 0,
                    "n_downloaded": 0,
                }
                continue
            if current is None:
                continue
            if not line.strip():
                continue
            match = _ASIN_RE.match(line)
            if match:
                current["asin"] = match.group(1)
                continue
            match = _TITLE_RE.match(line)
            if match:
                current["title"] = match.group(1).strip()
                continue
            match = _GROUP_RE.match(line)
            if match:
                current["group"] = match.group(1)
                continue
            match = _RANK_RE.match(line)
            if match:
                rank = int(match.group(1))
                current["salesrank"] = rank if rank > 0 else np.nan
                continue
            match = _REVIEWS_RE.match(line)
            if match:
                current["n_reviews"] = int(match.group(1))
                current["n_downloaded"] = int(match.group(2))
                try:
                    current["avg_rating"] = float(match.group(3))
                except ValueError:
                    current["avg_rating"] = np.nan
    flush()

    frame = pd.DataFrame(
        records,
        columns=[
            "product_id",
            "asin",
            "title",
            "group",
            "salesrank",
            "avg_rating",
            "n_reviews",
            "n_downloaded",
        ],
    )
    frame = frame.drop_duplicates(subset="product_id", keep="first")
    log.info("Metadata terbaca: %s produk", f"{len(frame):,}")
    return frame


def parse_ground_truth(path: Path) -> pd.DataFrame:
    """Baca komunitas ground-truth; tulis tabel panjang (community_id, node_id)."""
    rows: list[tuple[int, int]] = []
    sizes: list[int] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for community_id, line in enumerate(handle):
            nodes = [int(x) for x in line.split()]
            sizes.append(len(nodes))
            rows.extend((community_id, node) for node in nodes)
    frame = pd.DataFrame(rows, columns=["community_id", "node_id"])
    log.info(
        "Ground truth: %s komunitas, %s anggota (median %s node)",
        f"{len(sizes):,}",
        f"{len(frame):,}",
        int(np.median(sizes)),
    )
    return frame


def run_preprocess(force_download: bool = False) -> dict:
    """Jalankan seluruh pra-pemrosesan dan tulis artefak ke data/processed."""
    paths = download_all(force=force_download)

    with timed("Pra-pemrosesan amazon0302"):
        raw_edges, stats_main = parse_edges(paths["amazon0302"], directed=False)
        full_main, lcc_main = largest_component(raw_edges)
        save_edge_list(lcc_main, config.DATA_PROCESSED / "edges_amazon0302.csv")
        node_map = pd.DataFrame(
            {
                "graph_id": np.arange(lcc_main.vcount(), dtype=np.int32),
                "product_id": np.asarray(lcc_main.vs["original_id"], dtype=np.int64),
            }
        )
        node_map.to_csv(config.DATA_PROCESSED / "node_map.csv", index=False)

    with timed("Pra-pemrosesan komunitas ground-truth"):
        raw_com_edges, stats_com = parse_edges(paths["com_amazon_graph"], directed=False)
        _, lcc_com = largest_component(raw_com_edges)
        save_edge_list(lcc_com, config.DATA_PROCESSED / "edges_com_amazon.csv")
        pd.DataFrame(
            {
                "graph_id": np.arange(lcc_com.vcount(), dtype=np.int32),
                "product_id": np.asarray(lcc_com.vs["original_id"], dtype=np.int64),
            }
        ).to_csv(config.DATA_PROCESSED / "node_map_com.csv", index=False)
        ground_truth = parse_ground_truth(paths["com_amazon_communities"])
        ground_truth.to_csv(config.DATA_PROCESSED / "ground_truth.csv", index=False)

    with timed("Parsing metadata produk"):
        metadata = parse_metadata(paths["amazon_meta"])
        metadata.to_csv(config.DATA_PROCESSED / "metadata.csv", index=False)

    summary = {
        "amazon0302_raw": stats_main,
        "com_amazon_raw": stats_com,
        "amazon0302_full_nodes": full_main.vcount(),
        "amazon0302_lcc_nodes": lcc_main.vcount(),
        "amazon0302_lcc_edges": lcc_main.ecount(),
        "com_amazon_lcc_nodes": lcc_com.vcount(),
        "com_amazon_lcc_edges": lcc_com.ecount(),
        "metadata_products": int(len(metadata)),
        "ground_truth_rows": int(len(ground_truth)),
        "ground_truth_communities": int(ground_truth["community_id"].nunique()),
    }
    dump_json(config.DATA_PROCESSED / "preprocess_stats.json", summary)
    log.info("Pra-pemrosesan selesai.")
    return summary


if __name__ == "__main__":
    run_preprocess()
