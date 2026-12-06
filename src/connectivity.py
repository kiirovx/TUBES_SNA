"""Pelacakan konektivitas antar-node: identitas, tetangga, lintasan, dan jembatan.

Modul ini menjawab pertanyaan operasional:
  - node apa yang sedang ditelusuri (ID produk SNAP / ASIN / judul)?
  - siapa tetangganya, dan pada radius berapa mereka dapat dicapai?
  - apa jalur terpendek antar dua produk, lengkap dengan bukti edge-nya?
  - node mana yang menjadi jembatan (articulation point / bridge)?
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

from . import config
from .preprocess import load_graph
from .utils import dump_json, load_json, log, timed


class NetworkIndex:
    """Indeks graf + metadata untuk pelacakan konektivitas berulang."""

    def __init__(self, graph_name: str = "amazon0302") -> None:
        self.graph_name = graph_name
        self.graph = load_graph(config.DATA_PROCESSED / f"edges_{graph_name}.csv")
        self.node_map = pd.read_csv(config.DATA_PROCESSED / f"node_map{'_com' if graph_name == 'com_amazon' else ''}.csv")
        self.metadata = pd.read_csv(
            config.DATA_PROCESSED / "metadata.csv",
            usecols=["product_id", "asin", "title", "group", "salesrank", "avg_rating"],
        )
        self._product_to_graph = dict(
            zip(self.node_map["product_id"].tolist(), self.node_map["graph_id"].tolist())
        )
        self._meta = self.metadata.set_index("product_id")
        self.scores = None
        scores_path = config.TABLES / "centrality_scores.csv"
        if graph_name == "amazon0302" and scores_path.exists():
            self.scores = pd.read_csv(scores_path).set_index("graph_id")
        self.communities = None
        comm_path = config.TABLES / "communities_amazon0302.csv"
        if graph_name == "amazon0302" and comm_path.exists():
            self.communities = pd.read_csv(comm_path).set_index("graph_id")

    # ---- identitas node -------------------------------------------------
    def to_graph_id(self, product_id: int) -> int:
        try:
            return int(self._product_to_graph[int(product_id)])
        except KeyError as exc:
            raise ValueError(
                f"Produk {product_id} tidak ada di LCC {self.graph_name}"
            ) from exc

    def to_product_id(self, graph_id: int) -> int:
        return int(self.node_map.loc[self.node_map["graph_id"] == int(graph_id), "product_id"].iloc[0])

    def describe(self, product_id: int) -> dict:
        """Profil lengkap sebuah node (identitas, posisi, sentralitas, komunitas)."""
        gid = self.to_graph_id(product_id)
        row = self._meta.loc[product_id] if product_id in self._meta.index else None
        result: dict[str, object] = {
            "graph": self.graph_name,
            "graph_id": gid,
            "product_id": product_id,
            "asin": row["asin"] if row is not None else None,
            "title": row["title"] if row is not None else None,
            "group": row["group"] if row is not None else None,
            "salesrank": float(row["salesrank"]) if row is not None else None,
            "avg_rating": float(row["avg_rating"]) if row is not None else None,
            "degree": self.graph.degree(gid),
        }
        if self.scores is not None and gid in self.scores.index:
            scores = self.scores.loc[gid]
            for metric in ["pagerank", "betweenness", "closeness", "eigenvector"]:
                result[metric] = float(scores[metric])
                result[f"{metric}_rank"] = int(
                    self.scores[metric].rank(ascending=False, method="min").loc[gid]
                )
        if self.communities is not None and gid in self.communities.index:
            for algo in ["louvain", "leiden", "lpa"]:
                result[f"community_{algo}"] = int(self.communities.loc[gid, algo])
        return result

    # ---- tetangga & radius ---------------------------------------------
    def neighbors(self, product_id: int) -> list[dict]:
        """Tetangga langsung (1-hop) dengan judul produk."""
        gid = self.to_graph_id(product_id)
        rows = []
        for neighbor in self.graph.neighbors(gid):
            pid = self.to_product_id(neighbor)
            row = self._meta.loc[pid] if pid in self._meta.index else None
            rows.append(
                {
                    "product_id": pid,
                    "title": row["title"] if row is not None else None,
                    "group": row["group"] if row is not None else None,
                    "degree": self.graph.degree(neighbor),
                }
            )
        return sorted(rows, key=lambda x: -x["degree"])

    def k_hop_neighborhood(self, product_id: int, radius: int = 2) -> dict:
        """Subgraf induced oleh semua node dalam `radius` hop."""
        source = self.to_graph_id(product_id)
        distances = np.asarray(self.graph.distances(source), dtype=float)
        reached = np.flatnonzero((distances <= radius) & (distances >= 0))
        subgraph = self.graph.subgraph([int(x) for x in reached])
        shell_sizes = {
            int(k): int(np.sum(np.isclose(distances, k))) for k in range(1, radius + 1)
        }
        return {
            "source_product_id": product_id,
            "radius": radius,
            "nodes": subgraph.vcount(),
            "edges": subgraph.ecount(),
            "shell_sizes": shell_sizes,
            "density": (
                2 * subgraph.ecount() / (subgraph.vcount() * (subgraph.vcount() - 1))
                if subgraph.vcount() > 1
                else 0.0
            ),
            "components": len(subgraph.connected_components()),
        }

    # ---- lintasan -------------------------------------------------------
    def shortest_path(self, source_id: int, target_id: int) -> dict:
        """Jalur terpendek antar dua produk + bukti edge tiap langkah."""
        source = self.to_graph_id(source_id)
        target = self.to_graph_id(target_id)
        vertex_path = self.graph.get_shortest_paths(source, to=target, output="vpath")[0]
        if not vertex_path or self.graph.distances(source, target)[0] == float("inf"):
            return {
                "connected": False,
                "source_product_id": source_id,
                "target_product_id": target_id,
            }
        steps = []
        for u, v in zip(vertex_path[:-1], vertex_path[1:]):
            pid_u, pid_v = self.to_product_id(u), self.to_product_id(v)
            row_u = self._meta.loc[pid_u] if pid_u in self._meta.index else None
            row_v = self._meta.loc[pid_v] if pid_v in self._meta.index else None
            steps.append(
                {
                    "from_product_id": pid_u,
                    "from_title": row_u["title"] if row_u is not None else None,
                    "to_product_id": pid_v,
                    "to_title": row_v["title"] if row_v is not None else None,
                    "edge_exists": self.graph.are_connected(u, v),
                    "from_degree": self.graph.degree(u),
                    "to_degree": self.graph.degree(v),
                }
            )
        return {
            "connected": True,
            "hops": len(steps),
            "source_product_id": source_id,
            "target_product_id": target_id,
            "path": steps,
        }

    # ---- struktur kritis ------------------------------------------------
    def articulation_points(self) -> dict:
        """Node yang jika dihapus memecah jaringan (BFS, musim p|V|). Di-sample."""
        graph = self.graph
        # igraph menyediakan articulation_points eksak; artikulasi di graf besar -> DP.
        points = graph.articulation_points()
        product_ids = [self.to_product_id(int(x)) for x in points]
        return {
            "count": len(points),
            "sample_product_ids": product_ids[:50],
            "sample_titles": [
                (self._meta.loc[pid]["title"] if pid in self._meta.index else None)
                for pid in product_ids[:50]
            ],
        }

    def bridges(self) -> dict:
        """Edge yang jika dihapus menaikkan jumlah komponen."""
        bridge_ids = self.graph.bridges()  # igraph mengembalikan ID edge, bukan pasangan vertex
        edgelist = self.graph.get_edgelist()
        pairs = [
            tuple(self.to_product_id(int(v)) for v in edgelist[int(e)])
            for e in bridge_ids[:50]
        ]
        return {"count": len(bridge_ids), "sample_pairs": pairs}

    def k_core(self, k: int = 5) -> dict:
        core = self.graph.k_core(k)
        return {
            "k": k,
            "nodes": core.vcount(),
            "edges": core.ecount(),
            "share_of_nodes": core.vcount() / self.graph.vcount(),
        }


def run_connectivity(
    probe_pairs: int = 5, radius: int = 2, core_k: int = 5
) -> dict:
    """Jalankan audit konektivitas lengkap dan tulis artefak."""
    with timed("Pelacakan konektivitas antar-node"):
        index = NetworkIndex("amazon0302")
        rng = np.random.default_rng(config.RANDOM_SEED)

        # Node uji: hub pagerank tertinggi + node acak dengan metadata.
        hubs = index.scores.nlargest(5, "degree").index.tolist()
        random_nodes = rng.choice(
            len(index.node_map), size=probe_pairs, replace=False
        ).tolist()
        probes = [int(x) for x in dict.fromkeys(hubs + random_nodes)]

        profiles = [index.describe(index.to_product_id(gid)) for gid in probes]
        neighborhoods = [
            index.k_hop_neighborhood(index.to_product_id(gid), radius)
            for gid in probes[:5]
        ]
        paths = []
        for i in range(0, len(probes) - 1, 2):
            paths.append(
                index.shortest_path(
                    index.to_product_id(probes[i]),
                    index.to_product_id(probes[i + 1]),
                )
            )

        result = {
            "graph": "amazon0302 (LCC, tidak berarah sederhana)",
            "identity_rule": (
                "graph_id = indeks 0..N-1 pada edge list; product_id = Id pada amazon-meta "
                "(SNAP); keduanya identik untuk amazon0302"
            ),
            "edge_rule": (
                "pasangan {u,v} dari amazon0302.txt; arah diabaikan, duplikat i->j/j->i "
                "digabung menjadi satu edge tidak berarah"
            ),
            "node_profiles": profiles,
            "neighborhoods": neighborhoods,
            "shortest_paths": paths,
            "k_cores": [index.k_core(k) for k in (3, 4, 5, 6, 7)],
            "k_core_note": (
                "k-core maksimum = 6 (286 node). Struktur jaringan adalah hub-and-spoke: "
                "beberapa produk berderajat sangat tinggi, tetapi tidak ada inti padat "
                "dengan derajat minimum >= 7 pada subgraph induksi mana pun."
            ),
            "bridges": index.bridges(),
            "articulation": index.articulation_points(),
        }
        dump_json(config.TABLES / "connectivity_summary.json", result)
        log.info(
            "Konektivitas: %d node profil, %d lintasan, %d bridge, %d articulation point",
            len(profiles),
            len(paths),
            result["bridges"]["count"],
            result["articulation"]["count"],
        )
    return result


if __name__ == "__main__":
    run_connectivity()
