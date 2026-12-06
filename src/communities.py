"""Deteksi komunitas: Louvain, Leiden, Label Propagation + evaluasi."""

from __future__ import annotations

import random

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from . import config
from .preprocess import load_graph
from .utils import dump_json, load_json, log, timed

ALGORITHMS = ("louvain", "leiden", "lpa")


def _seed_igraph(seed: int = config.RANDOM_SEED) -> None:
    """RNG igraph untuk hasil yang dapat direproduksi."""
    try:
        ig.set_random_number_generator(random.Random(seed))
    except (AttributeError, TypeError):  # versi igraph lama
        random.seed(seed)


def detect_communities(graph: ig.Graph) -> dict[str, list[int]]:
    """Jalankan tiga algoritma dan kembalikan membership per node."""
    _seed_igraph()
    log.info("Louvain ...")
    louvain = graph.community_multilevel(resolution=1.0)
    log.info("Leiden ...")
    try:
        leiden = leidenalg.find_partition(
            graph,
            leidenalg.ModularityVertexPartition,
            seed=config.RANDOM_SEED,
        )
    except TypeError:  # kompatibilitas versi lama
        leiden = leidenalg.find_partition(graph, leidenalg.ModularityVertexPartition)
    log.info("Label Propagation ...")
    lpa = graph.community_label_propagation()
    return {
        "louvain": list(louvain.membership),
        "leiden": list(leiden.membership),
        "lpa": list(lpa.membership),
    }


def evaluate_internal(graph: ig.Graph, membership: list[int]) -> dict:
    """Modularitas, konduktansi rata-rata, dan distribusi ukuran komunitas."""
    labels = np.asarray(membership, dtype=np.int64)
    edges = np.asarray(graph.get_edgelist(), dtype=np.int64)
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    n_communities = int(labels.max()) + 1

    volumes = np.bincount(labels, weights=degrees, minlength=n_communities)
    cut_source = np.bincount(labels[edges[:, 0]], minlength=n_communities)
    cut_target = np.bincount(labels[edges[:, 1]], minlength=n_communities)
    internal = np.bincount(
        labels[edges[:, 0]][labels[edges[:, 0]] == labels[edges[:, 1]]],
        minlength=n_communities,
    )
    cut = cut_source + cut_target - 2 * internal
    conductance = np.divide(
        cut,
        volumes,
        out=np.zeros(n_communities, dtype=float),
        where=volumes > 0,
    )
    sizes = np.bincount(labels, minlength=n_communities)
    nonzero = sizes[sizes > 0]
    top10_share = float(np.sort(sizes)[-10:].sum() / labels.size)
    return {
        "communities": n_communities,
        "modularity": float(graph.modularity(labels.tolist())),
        "conductance_mean": float(conductance.mean()),
        "conductance_volume_weighted": float(
            np.average(conductance, weights=volumes) if volumes.sum() else 0
        ),
        "size_min": int(nonzero.min()),
        "size_median": float(np.median(nonzero)),
        "size_max": int(nonzero.max()),
        "top10_node_share": top10_share,
    }


def _ground_truth_labels() -> tuple[pd.DataFrame, dict]:
    """Petakan ground-truth tumpang tindih ke satu label per node.

    Komunitas Amazon bersifat overlapping. Untuk evaluasi berbasis label tunggal,
    sebuah node yang muncul di banyak komunitas ditetapkan pada komunitas pertama
    (file top5000 diurutkan berdasarkan kualitas oleh Yang & Leskovec, 2015).
    """
    frame = pd.read_csv(config.DATA_PROCESSED / "ground_truth.csv")
    node_map = pd.read_csv(config.DATA_PROCESSED / "node_map_com.csv")
    counts = frame.groupby("node_id")["community_id"].nunique()
    labels = frame.drop_duplicates("node_id", keep="first")
    mapped = labels.merge(node_map, left_on="node_id", right_on="product_id", how="inner")
    stats = {
        "ground_truth_rows": int(len(frame)),
        "ground_truth_communities": int(frame["community_id"].nunique()),
        "unique_labeled_nodes": int(len(labels)),
        "nodes_with_multiple_labels": int((counts > 1).sum()),
        "labeled_nodes_present_in_lcc": int(len(mapped)),
        "coverage": len(mapped) / max(len(node_map), 1),
    }
    return mapped[["graph_id", "community_id"]].reset_index(drop=True), stats


def run_communities(validation_only: bool = False) -> dict:
    """Deteksi komunitas pada graf utama dan validasi pada com-Amazon."""
    if validation_only:
        internal = load_json(config.TABLES / "community_summary.json")["amazon0302"]
    else:
        with timed("Deteksi komunitas - graf amazon0302"):
            graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
            partitions = detect_communities(graph)
            membership_frame = pd.DataFrame(
                {"graph_id": np.arange(graph.vcount(), dtype=np.int32)}
            )
            for name, membership in partitions.items():
                membership_frame[name] = np.asarray(membership, dtype=np.int32)
            membership_frame.to_csv(
                config.TABLES / "communities_amazon0302.csv", index=False
            )
            internal = {
                name: evaluate_internal(graph, partitions[name]) for name in ALGORITHMS
            }
            for name in ALGORITHMS:
                log.info(
                    "%-8s: %d komunitas, modularitas=%.4f, konduktansi=%.4f",
                    name,
                    internal[name]["communities"],
                    internal[name]["modularity"],
                    internal[name]["conductance_mean"],
                )

    with timed("Validasi komunitas - com-Amazon ground-truth"):
        truth, truth_stats = _ground_truth_labels()
        com_graph = load_graph(config.DATA_PROCESSED / "edges_com_amazon.csv")
        keep = truth["graph_id"].to_numpy(dtype=np.int64)
        induced = com_graph.subgraph([int(x) for x in keep])
        truth_labels = truth["community_id"].to_numpy(dtype=np.int64)
        validation_partitions = detect_communities(induced)
        validation = {}
        for name, membership in validation_partitions.items():
            predicted = np.asarray(membership, dtype=np.int64)
            validation[name] = {
                "nmi": float(
                    normalized_mutual_info_score(truth_labels, predicted)
                ),
                "ari": float(adjusted_rand_score(truth_labels, predicted)),
                "modularity": float(induced.modularity(predicted.tolist())),
                "communities": int(predicted.max()) + 1,
            }
            log.info(
                "Validasi %-8s: NMI=%.4f ARI=%.4f modularitas=%.4f",
                name,
                validation[name]["nmi"],
                validation[name]["ari"],
                validation[name]["modularity"],
            )

    result = {
        "amazon0302": internal,
        "ground_truth": {**truth_stats, "evaluated_nodes": int(len(truth))},
        "validation_com_amazon": validation,
        "note": (
            "NMI/ARI dihitung pada subgraph com-Amazon untuk node berlabel ground-truth; "
            "komunitas yang tumpang tindih dipetakan ke komunitas pertama (peringkat "
            "kualitas tertinggi). amazon0302 dan com-Amazon adalah snapshot berbeda."
        ),
    }
    dump_json(config.TABLES / "community_summary.json", result)
    return result


if __name__ == "__main__":
    run_communities()
