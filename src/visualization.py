"""Visualisasi NetworkX/Matplotlib dan ekspor siap Gephi (CSV + GEXF)."""

from __future__ import annotations

import shutil

import igraph as ig
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from . import config
from .preprocess import load_graph
from .utils import dump_json, load_json, log, timed

PALETTE = ["#2b6cb0", "#c53030", "#2f855a", "#d69e2e", "#805ad5", "#dd6b20"]


def _style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linestyle="--")


def plot_degree_distribution() -> None:
    frame = pd.read_csv(config.TABLES / "degree_distribution.csv")
    degree = frame["degree"].to_numpy()
    count = frame["count"].to_numpy()
    topology = load_json(config.TABLES / "topology_summary.json")
    alpha = topology["degree"]["power_law_fit"]["alpha"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(degree, count, marker="o", markersize=3, linestyle="none", alpha=0.65)
    fit = count[degree == 1][0] * (degree**-alpha)
    ax.loglog(degree, fit, "--", color="crimson", label=f"power-law α≈{alpha}")
    _style_axis(ax, "Distribusi Derajat (log-log)", "Derajat", "Jumlah node")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "01_degree_distribution.png", dpi=160)
    plt.close(fig)


def plot_centrality_salesrank() -> None:
    scores = pd.read_csv(
        config.TABLES / "centrality_scores.csv",
        usecols=["degree", "pagerank", "log10_salesrank", "avg_rating"],
    )
    sample = scores.dropna(subset=["log10_salesrank"]).sample(
        n=min(6000, len(scores)), random_state=config.RANDOM_SEED
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ["degree", "pagerank"]):
        ax.hexbin(
            sample["log10_salesrank"],
            sample[metric],
            gridsize=45,
            bins="log",
            cmap="Blues",
            mincnt=1,
        )
        _style_axis(
            ax,
            f"{metric} vs Sales Rank",
            "log10(sales rank)  ← lebih kecil = lebih laris",
            metric,
        )
    fig.tight_layout()
    fig.savefig(config.FIGURES / "02_centrality_salesrank.png", dpi=160)
    plt.close(fig)


def plot_community_network() -> None:
    graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
    membership = pd.read_csv(
        config.TABLES / "communities_amazon0302.csv", usecols=["graph_id", "louvain"]
    )
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    keep = np.argsort(-degrees)[: config.VIS_NODE_LIMIT]
    subgraph = graph.subgraph([int(x) for x in keep])
    mapping = {old: new for new, old in enumerate(keep)}
    network = nx.Graph()
    network.add_nodes_from(range(subgraph.vcount()))
    network.add_edges_from(subgraph.get_edgelist())
    labels = membership["louvain"].to_numpy()[keep]
    _, labels = np.unique(labels, return_inverse=True)
    positions = nx.spring_layout(network, seed=config.RANDOM_SEED, iterations=40)
    colormap = matplotlib.colormaps.get_cmap("tab20").resampled(int(labels.max()) + 1)
    fig, ax = plt.subplots(figsize=(10, 7))
    nx.draw_networkx_nodes(
        network,
        positions,
        node_color=labels,
        node_size=40,
        cmap=colormap,
        alpha=0.9,
        ax=ax,
    )
    nx.draw_networkx_edges(network, positions, alpha=0.15, width=0.5, ax=ax)
    ax.set_title(
        f"Subgraf {subgraph.vcount()} produk berderajat tertinggi\n(warna = komunitas Louvain)",
        fontsize=13,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "03_community_network.png", dpi=160)
    plt.close(fig)


def plot_diffusion() -> None:
    curves = pd.read_csv(config.TABLES / "diffusion_curves.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, group), color in zip(curves.groupby("strategy"), PALETTE):
        ax.plot(group["step"], group["adoption_share"] * 100, label=name, color=color, lw=2)
    _style_axis(
        ax,
        "Difusi Independent Cascade (p=0.05)",
        "Langkah cascade",
        "Proporsi node teradopsi (%)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "04_diffusion_curves.png", dpi=160)
    plt.close(fig)


def plot_algorithm_comparison() -> None:
    summary = load_json(config.TABLES / "community_summary.json")
    validation = summary["validation_com_amazon"]
    names = list(validation)
    nmi = [validation[name]["nmi"] for name in names]
    ari = [validation[name]["ari"] for name in names]
    modularity = [
        summary["amazon0302"][name]["modularity"] for name in names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, nmi, 0.4, label="NMI", color=PALETTE[0])
    axes[0].bar(x + 0.2, ari, 0.4, label="ARI", color=PALETTE[1])
    axes[0].set_xticks(x, [name.upper() for name in names])
    _style_axis(axes[0], "Kesesuaian dengan ground-truth", "", "Skor")
    axes[0].legend()
    axes[1].bar(x, modularity, color=PALETTE[2])
    axes[1].set_xticks(x, [name.upper() for name in names])
    _style_axis(axes[1], "Modularitas pada amazon0302", "", "Q")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "05_algorithm_comparison.png", dpi=160)
    plt.close(fig)


def export_gephi() -> list[str]:
    """Tulis node attributes, edge list siap Gephi, GEXF fokus, dan adjacency sparse."""
    graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
    node_map = pd.read_csv(config.DATA_PROCESSED / "node_map.csv")
    scores = pd.read_csv(config.TABLES / "centrality_scores.csv")
    communities = pd.read_csv(config.TABLES / "communities_amazon0302.csv")
    metadata = pd.read_csv(
        config.DATA_PROCESSED / "metadata.csv",
        usecols=["product_id", "title", "group", "salesrank", "avg_rating"],
    )

    score_columns = [
        col
        for col in scores.columns
        if col not in {"product_id", "salesrank", "avg_rating", "log10_salesrank"}
    ]
    nodes = node_map.merge(scores[score_columns], on="graph_id", how="left")
    nodes = nodes.merge(communities, on="graph_id", how="left")
    nodes = nodes.merge(metadata, on="product_id", how="left")
    nodes = nodes.rename(
        columns={
            "louvain": "community_louvain",
            "leiden": "community_leiden",
            "lpa": "community_lpa",
        }
    )
    nodes["label"] = nodes["title"].fillna(nodes["product_id"].astype(str))
    nodes.to_csv(config.GEPHI / "node_attributes.csv", index=False)
    shutil.copyfile(
        config.DATA_PROCESSED / "edges_amazon0302.csv",
        config.GEPHI / "edges_amazon0302.csv",
    )

    # GEXF subgraph fokus agar dapat langsung dibuka di Gephi.
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    keep = np.sort(np.argsort(-degrees)[: config.GEPHI_GEXF_NODES])
    focus = graph.subgraph([int(x) for x in keep])
    old_to_new = {old: new for new, old in enumerate(keep)}
    attribute_frame = nodes.set_index("graph_id")
    for column in [
        "label",
        "group",
        "salesrank",
        "avg_rating",
        "degree",
        "pagerank",
        "betweenness",
        "closeness",
        "eigenvector",
        "community_louvain",
    ]:
        values = []
        for old in keep:
            value = (
                attribute_frame.at[int(old), column]
                if int(old) in attribute_frame.index
                else None
            )
            if value is None or (isinstance(value, float) and np.isnan(value)):
                values.append(None)
            elif hasattr(value, "item"):
                values.append(value.item())
            else:
                values.append(value)
        focus.vs[column] = values

    # igraph 1.x tidak memiliki penulis GEXF; gunakan NetworkX untuk ekspor GEXF.
    gexf_graph = nx.Graph()
    gexf_graph.add_nodes_from(range(focus.vcount()))
    gexf_graph.add_edges_from(focus.get_edgelist())
    attribute_names = [
        "label",
        "group",
        "salesrank",
        "avg_rating",
        "degree",
        "pagerank",
        "betweenness",
        "closeness",
        "eigenvector",
        "community_louvain",
    ]
    for vertex_id in range(focus.vcount()):
        for name in attribute_names:
            value = focus.vs[name][vertex_id]
            if value is not None and (not isinstance(value, float) or not np.isnan(value)):
                gexf_graph.nodes[vertex_id][name] = value
    nx.write_gexf(gexf_graph, str(config.GEPHI / "focus_subgraph.gexf"))

    # Adjacency sparse untuk node inti (format matriks, pelengkap edge list).
    edge_pairs = np.asarray(focus.get_edgelist(), dtype=np.int32)
    size = focus.vcount()
    matrix = sparse.csr_matrix(
        (np.ones(len(edge_pairs), dtype=np.int8), (edge_pairs[:, 0], edge_pairs[:, 1])),
        shape=(size, size),
    )
    sparse.save_npz(config.GEPHI / "adjacency_core.npz", matrix)

    return [
        "node_attributes.csv",
        "edges_amazon0302.csv",
        "focus_subgraph.gexf",
        "adjacency_core.npz",
    ]


def run_visualization() -> dict:
    with timed("Visualisasi & ekspor Gephi"):
        plot_degree_distribution()
        plot_centrality_salesrank()
        plot_community_network()
        plot_diffusion()
        plot_algorithm_comparison()
        exported = export_gephi()
        manifest = {
            "figures": sorted(path.name for path in config.FIGURES.glob("*.png")),
            "gephi_exports": exported,
        }
        dump_json(config.TABLES / "visualization_manifest.json", manifest)
        log.info("Visualisasi: %d gambar, %d ekspor Gephi", len(manifest["figures"]), len(exported))
    return manifest


if __name__ == "__main__":
    run_visualization()
