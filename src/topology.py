"""Deskripsi struktur jaringan: ukuran, densitas, derajat, clustering, dan lintasan."""

from __future__ import annotations

import numpy as np
import igraph as ig

from . import config
from .preprocess import load_graph
from .utils import dump_json, log, timed


def _sample_pivots(graph: ig.Graph, n_pivots: int, rng: np.random.Generator) -> list[int]:
    """Kombinasi node berderajat tinggi dan node acak untuk estimasi BFS."""
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    n_hubs = max(1, n_pivots // 4)
    hubs = np.argsort(-degrees)[:n_hubs].tolist()
    rest = rng.choice(graph.vcount(), size=min(n_pivots - n_hubs, graph.vcount()), replace=False)
    return list(dict.fromkeys(hubs + [int(x) for x in rest]))


def _powerlaw_alpha(degrees: np.ndarray) -> dict:
    """Estimasi MLE sederhana untuk eksponen power-law dengan xmin = 1."""
    positive = degrees[degrees >= 1].astype(float)
    if len(positive) < 10:
        return {"alpha": None, "xmin": 1, "note": "data tidak cukup"}
    xmin = float(positive.min())
    alpha = 1.0 + len(positive) / np.sum(np.log(positive / xmin))
    return {
        "alpha": round(float(alpha), 4),
        "xmin": xmin,
        "note": "MLE kontinu, xmin = derajat minimum positif",
    }


def run_topology(pivots: int = config.PATH_PIVOTS) -> dict:
    """Hitung metrik topologi dasar pada LCC amazon0302."""
    with timed("Analisis topologi jaringan"):
        graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
        n, m = graph.vcount(), graph.ecount()
        degrees = np.asarray(graph.degree(), dtype=np.int64)

        log.info("Menghitung koefisien clustering ...")
        local_cc = np.asarray(graph.transitivity_local_undirected(mode="zero"), dtype=float)
        global_cc = float(graph.transitivity_undirected())
        # CC lokal = triangle_through_v / C(deg,2); jumlah ini menghitung tiap triangle 3x.
        triangles = int(round(np.sum(local_cc * degrees * (degrees - 1) / 2) / 3))

        log.info("Menghitung assortativitas derajat ...")
        assortativity = float(graph.assortativity_degree())

        rng = np.random.default_rng(config.RANDOM_SEED)
        pivot_nodes = _sample_pivots(graph, pivots, rng)
        log.info("Estimasi lintasan dari %d pivot BFS ...", len(pivot_nodes))
        sampled_distances: list[float] = []
        per_pivot_max: list[int] = []
        for pivot in pivot_nodes:
            distances = np.asarray(graph.distances(pivot), dtype=float)
            finite = distances[np.isfinite(distances)]
            if finite.size:
                sampled_distances.append(finite)
                per_pivot_max.append(int(finite.max()))
        all_distances = np.concatenate(sampled_distances)
        components = graph.connected_components()
        component_sizes = sorted((len(c) for c in components), reverse=True)

        degree_values, degree_counts = np.unique(degrees, return_counts=True)
        distribution = np.column_stack([degree_values, degree_counts])
        np.savetxt(
            config.TABLES / "degree_distribution.csv",
            distribution,
            delimiter=",",
            header="degree,count",
            comments="",
            fmt="%d",
        )

        result = {
            "nodes": n,
            "edges": m,
            "density": 2 * m / (n * (n - 1)),
            "connected_components": len(components),
            "largest_component_nodes": int(component_sizes[0]),
            "largest_component_share": component_sizes[0] / n,
            "degree": {
                "mean": float(degrees.mean()),
                "median": float(np.median(degrees)),
                "std": float(degrees.std()),
                "min": int(degrees.min()),
                "max": int(degrees.max()),
                "p95": float(np.percentile(degrees, 95)),
                "p99": float(np.percentile(degrees, 99)),
                "share_degree_1": float(np.mean(degrees == 1)),
                "power_law_fit": _powerlaw_alpha(degrees),
            },
            "clustering": {
                "global_transitivity": global_cc,
                "mean_local": float(np.mean(local_cc)),
                "median_local": float(np.median(local_cc)),
                "triangles": triangles,
            },
            "paths": {
                "pivot_count": len(pivot_nodes),
                "sampled_pairs": int(all_distances.size),
                "mean_hops": float(all_distances.mean()),
                "median_hops": float(np.median(all_distances)),
                "p90_hops": float(np.percentile(all_distances, 90)),
                "p95_hops": float(np.percentile(all_distances, 95)),
                "effective_diameter_p90": float(np.percentile(all_distances, 90)),
                "diameter_lower_bound": int(max(per_pivot_max)),
                "method": "estimasi BFS dari pivot derajat tinggi + acak (bukan eksak)",
            },
            "assortativity_degree": assortativity,
        }
        dump_json(config.TABLES / "topology_summary.json", result)
        log.info(
            "Topologi: %d node, %d edge, densitas %.3g, diameter>=%d, CC=%.4f",
            n,
            m,
            result["density"],
            result["paths"]["diameter_lower_bound"],
            global_cc,
        )
    return result


if __name__ == "__main__":
    run_topology()
