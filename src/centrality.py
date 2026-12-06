"""Metrik sentralitas + korelasi Spearman terhadap sales rank dan rating."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .preprocess import load_graph
from .utils import dump_json, log, timed


def compute_betweenness(graph, strategy: str = "core", cutoff: int = config.BETWEENNESS_CUTOFF):
    """Betweenness aproximatif.

    - "core": eksak pada subgraph inti (node berderajat tertinggi), 0 di luar inti.
    - "cutoff": seluruh graf dengan batas panjang lintasan (raph cutoff).
    """
    if strategy == "cutoff":
        log.info("Betweenness cutoff=%d pada seluruh graf ...", cutoff)
        return np.asarray(graph.betweenness(directed=False, cutoff=cutoff), dtype=float)
    if strategy == "core":
        degrees = np.asarray(graph.degree(), dtype=np.int64)
        core_ids = np.argsort(-degrees)[: config.BETWEENNESS_MAX_NODES]
        log.info(
            "Betweenness eksak pada subgraph inti %d node ...", len(core_ids)
        )
        core_graph = graph.subgraph([int(i) for i in core_ids])
        core_values = np.asarray(core_graph.betweenness(directed=False), dtype=float)
        values = np.zeros(graph.vcount(), dtype=float)
        values[core_ids] = core_values
        return values
    raise ValueError(f"Strategi betweenness tidak dikenal: {strategy}")


def compute_closeness(graph, pivots: int) -> tuple[np.ndarray, list[int]]:
    """Closeness approksimasi dari BFS pivot: n_pivot / total jarak ke pivot."""
    rng = np.random.default_rng(config.RANDOM_SEED + 1)
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    n_hubs = max(1, pivots // 4)
    hubs = np.argsort(-degrees)[:n_hubs].tolist()
    random_nodes = rng.choice(
        graph.vcount(), size=min(pivots - n_hubs, graph.vcount()), replace=False
    )
    sources = list(dict.fromkeys(hubs + [int(x) for x in random_nodes]))
    log.info("Closeness approksimasi dari %d sumber BFS ...", len(sources))
    distances = np.asarray(graph.distances(sources), dtype=float)
    distances[~np.isfinite(distances)] = graph.vcount()
    closeness = len(sources) / np.maximum(distances.sum(axis=0), 1.0)
    return closeness, sources


def _spearman(series: pd.Series, target: pd.Series) -> dict:
    mask = series.notna() & target.notna()
    if mask.sum() < 3:
        return {"rho": None, "p_value": None, "n": int(mask.sum())}
    rho, pvalue = stats.spearmanr(series[mask], target[mask])
    return {
        "rho": round(float(rho), 6),
        "p_value": float(pvalue),
        "n": int(mask.sum()),
    }


def run_centrality(
    betweenness_strategy: str = "cutoff", pivots: int = config.PATH_PIVOTS
) -> dict:
    """Hitung metrik sentralitas dan hubungannya dengan metadata produk."""
    with timed("Analisis sentralitas"):
        graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
        node_map = pd.read_csv(config.DATA_PROCESSED / "node_map.csv")
        metadata = pd.read_csv(
            config.DATA_PROCESSED / "metadata.csv",
            usecols=["product_id", "title", "group", "salesrank", "avg_rating"],
        )

        scores = pd.DataFrame({"graph_id": np.arange(graph.vcount(), dtype=np.int32)})
        scores["degree"] = graph.degree()
        log.info("Menghitung PageRank ...")
        scores["pagerank"] = np.asarray(graph.pagerank(), dtype=float)
        log.info("Menghitung eigenvector centrality ...")
        try:
            scores["eigenvector"] = np.asarray(
                graph.eigenvector_centrality(scale=True), dtype=float
            )
        except Exception as exc:  # noqa: BLE001 - ARPACK bisa gagal konvergen
            log.warning("Eigenvector gagal (%s); fallback ke PageRank", exc)
            scores["eigenvector"] = scores["pagerank"]

        scores["betweenness"] = compute_betweenness(graph, betweenness_strategy)
        scores["closeness"], closeness_sources = compute_closeness(graph, pivots)
        scores = scores.merge(node_map, on="graph_id", how="left")
        scores = scores.merge(metadata, on="product_id", how="left")

        # Sales rank: makin kecil makin laris -> gunakan -log10(rank) sebagai "popularitas".
        valid_rank = scores["salesrank"].dropna()
        valid_rank = valid_rank[valid_rank > 0]
        log10_rank = np.log10(valid_rank.replace(0, np.nan))
        scores["log10_salesrank"] = np.nan
        scores.loc[log10_rank.index, "log10_salesrank"] = log10_rank
        scores["popularity"] = -scores["log10_salesrank"]

        metrics = ["degree", "pagerank", "betweenness", "closeness", "eigenvector"]
        correlations: dict[str, dict] = {}
        for metric in metrics:
            correlations[metric] = {
                "vs_log_salesrank": _spearman(scores[metric], scores["log10_salesrank"]),
                "vs_avg_rating": _spearman(scores[metric], scores["avg_rating"]),
            }
            log.info(
                "%-12s vs log10(salesrank): rho=%s | vs rating: rho=%s",
                metric,
                correlations[metric]["vs_log_salesrank"]["rho"],
                correlations[metric]["vs_avg_rating"]["rho"],
            )

        numeric_cols = [
            "graph_id",
            "product_id",
            *metrics,
            "salesrank",
            "avg_rating",
            "log10_salesrank",
        ]
        scores[numeric_cols].to_csv(
            config.TABLES / "centrality_scores.csv", index=False
        )

        top_rows: list[pd.DataFrame] = []
        for metric in metrics:
            top = scores.nlargest(config.CENTRALITY_TOP_N, metric).copy()
            top["metric"] = metric
            top_rows.append(
                top[
                    [
                        "metric",
                        "graph_id",
                        "product_id",
                        "title",
                        "group",
                        "salesrank",
                        "avg_rating",
                        metric,
                    ]
                ].rename(columns={metric: "score"})
            )
        tops = pd.concat(top_rows, ignore_index=True)
        tops.to_csv(config.TABLES / "top_products.csv", index=False)

        result = {
            "method": {
                "betweenness": (
                    f"eksak pada subgraph inti {config.BETWEENNESS_MAX_NODES} node"
                    if betweenness_strategy == "core"
                    else f"cutoff={config.BETWEENNESS_CUTOFF} pada seluruh graf"
                ),
                "closeness": (
                    f"approksimasi BFS dari {len(closeness_sources)} pivot "
                    "(akar kemiripan + acak)"
                ),
                "pagerank": "igraph ARPACK, damping 0.85",
                "eigenvector": "igraph ARPACK",
            },
            "coverage": {
                "nodes_with_metadata": int(scores["salesrank"].notna().sum()),
                "nodes_with_rating": int(scores["avg_rating"].notna().sum()),
                "nodes_total": int(len(scores)),
            },
            "correlations_spearman": correlations,
            "top_summary": {
                metric: {
                    "product_id": int(row.product_id),
                    "title": row.title,
                    "score": float(getattr(row, metric)),
                }
                for metric in metrics
                for row in [scores.nlargest(1, metric).iloc[0]]
            },
        }
        dump_json(config.TABLES / "centrality_summary.json", result)
        log.info("Sentralitas selesai; tabel tersimpan di outputs/tables.")
    return result


if __name__ == "__main__":
    run_centrality()
