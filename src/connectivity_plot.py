"""Visualisasi penelusuran konektivitas: ego-network dan lintasan lintas komunitas."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .connectivity import NetworkIndex  # noqa: E402
from .utils import load_json, log, timed  # noqa: E402


def plot_connectivity() -> dict:
    """Dua panel: (a) ego 1-hop hub, (b) jalur terpendek antar dua produk."""
    with timed("Visualisasi penelusuran konektivitas"):
        index = NetworkIndex("amazon0302")
        summary = load_json(config.TABLES / "connectivity_summary.json")

        hub = int(summary["node_profiles"][0]["product_id"])
        neighbors = index.neighbors(hub)[:25]  # top-25 tetangga berderajat tertinggi
        neighbor_ids = [int(n["product_id"]) for n in neighbors]
        neighbor_degrees = [int(n["degree"]) for n in neighbors]

        ego = nx.Graph()
        ego.add_node(hub, kind="hub")
        for pid, deg in zip(neighbor_ids, neighbor_degrees):
            ego.add_node(pid, kind="neighbor", degree=deg)
            ego.add_edge(hub, pid)
        positions = nx.circular_layout(ego)

        fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
        ax = axes[0]
        colors = ["#c53030" if n == hub else "#2b6cb0" for n in ego.nodes()]
        sizes = [900 if n == hub else 150 + 6 * min(d, 30) for n, d in zip(
            ego.nodes(), [420] + neighbor_degrees
        )]
        nx.draw_networkx_edges(ego, positions, alpha=0.35, ax=ax)
        nx.draw_networkx_nodes(ego, positions, node_color=colors, node_size=sizes, ax=ax)
        for pid in neighbor_ids:
            ax.text(
                positions[pid][0] * 1.16,
                positions[pid][1] * 1.16,
                str(pid),
                fontsize=6.5,
                ha="center",
                va="center",
            )
        ax.text(0, 0, "HUB", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        title = summary["node_profiles"][0]["title"] or "-"
        ax.set_title(
            f"Ego-network 1-hop — {str(title)[:40]}\n"
            f"Menampilkan 25 dari {summary['node_profiles'][0]['degree']} tetangga (diurutkan per derajat)",
            fontweight="bold",
        )
        ax.axis("off")

        ax = axes[1]
        chosen = next(p for p in summary["shortest_paths"] if p["connected"] and p["hops"] >= 3)
        path_nodes: list[int] = []
        edge_labels: dict[tuple[int, int], str] = {}
        for step in chosen["path"]:
            a, b = int(step["from_product_id"]), int(step["to_product_id"])
            if not path_nodes:
                path_nodes.append(a)
            path_nodes.append(b)
            edge_labels[(a, b)] = f"derajat {step['from_degree']}→{step['to_degree']}"

        labels: dict[int, str] = {}
        for pid in path_nodes:
            profile = index.describe(pid)
            short = str(profile["title"])[:24] if profile["title"] else str(pid)
            labels[pid] = f"{pid}\n{short}"
        path_graph = nx.Graph()
        path_graph.add_edges_from(zip(path_nodes[:-1], path_nodes[1:]))
        path_pos = nx.spring_layout(path_graph, seed=config.RANDOM_SEED, k=1.2)
        nx.draw_networkx_nodes(
            path_graph, path_pos, node_color="#2f855a", node_size=1400, ax=ax
        )
        nx.draw_networkx_edges(path_graph, path_pos, width=3, edge_color="#c53030", ax=ax)
        nx.draw_networkx_labels(
            path_graph, path_pos, labels, font_size=7.5, ax=ax
        )
        ax.set_title(
            f"Jalur terpendek — {chosen['source_product_id']} → {chosen['target_product_id']} "
            f"({chosen['hops']} hop)",
            fontweight="bold",
        )
        ax.axis("off")

        fig.suptitle(
            "Penelusuran Konektivitas Antar Node — Amazon Co-Purchase",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout()
        target = config.FIGURES / "10_connectivity_tracing.png"
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        log.info("Visualisasi konektivitas: %s", target.name)
        return {"figure": str(target), "hub": hub, "path_hops": chosen["hops"]}


if __name__ == "__main__":
    plot_connectivity()
