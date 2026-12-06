"""Simulasi difusi independent cascade untuk perbandingan strategi seed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .preprocess import load_graph
from .utils import dump_json, log, timed


def _adjacency(graph) -> list[np.ndarray]:
    edges = np.asarray(graph.get_edgelist(), dtype=np.int32)
    n = graph.vcount()
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    return [np.asarray(items, dtype=np.int32) for items in neighbors]


def _cascade(
    adjacency: list[np.ndarray],
    seeds: np.ndarray,
    probability: float,
    rng: np.random.Generator,
) -> tuple[int, list[int]]:
    """Satu runs independent cascade; kembalikan (total aktif, kurva kumulatif)."""
    active = np.zeros(len(adjacency), dtype=bool)
    active[seeds] = True
    frontier = seeds
    cumulative = [int(len(seeds))]
    while frontier.size:
        targets = np.concatenate([adjacency[node] for node in frontier])
        if targets.size == 0:
            break
        # Satu kali undian untuk seluruh kandidat pada langkah ini (vectorized).
        candidates = np.unique(targets[rng.random(targets.size) < probability])
        newly = candidates[~active[candidates]]
        if newly.size == 0:
            break
        active[newly] = True
        frontier = newly
        cumulative.append(cumulative[-1] + int(newly.size))
    return int(active.sum()), cumulative


def run_diffusion(
    trials: int = config.DIFFUSION_TRIALS, probability: float = config.DIFFUSION_PROB
) -> dict:
    """Bandingkan difusi dari seed berbasis sentralitas vs seed acak."""
    with timed("Simulasi difusi independent cascade"):
        graph = load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")
        adjacency = _adjacency(graph)
        scores = pd.read_csv(
            config.TABLES / "centrality_scores.csv",
            usecols=["graph_id", "degree", "pagerank", "betweenness", "closeness"],
        )
        strategies: dict[str, np.ndarray] = {
            metric: scores.nlargest(config.DIFFUSION_SEEDS, metric)["graph_id"].to_numpy(dtype=np.int32)
            for metric in ("degree", "pagerank", "betweenness", "closeness")
        }
        rng = np.random.default_rng(config.RANDOM_SEED)
        strategies["random"] = rng.choice(
            graph.vcount(), size=config.DIFFUSION_SEEDS, replace=False
        ).astype(np.int32)

        results: dict[str, dict] = {}
        curves: list[pd.DataFrame] = []
        for name, seeds in strategies.items():
            totals: list[int] = []
            step_lists: list[list[int]] = []
            for trial in range(trials):
                total, curve = _cascade(adjacency, seeds, probability, rng)
                totals.append(total)
                step_lists.append(curve)
            max_steps = max(len(curve) for curve in step_lists)
            padded = np.array(
                [
                    curve + [curve[-1]] * (max_steps - len(curve))
                    for curve in step_lists
                ],
                dtype=float,
            )
            mean_curve = padded.mean(axis=0) / graph.vcount()
            curves.append(
                pd.DataFrame(
                    {"strategy": name, "step": np.arange(max_steps), "adoption_share": mean_curve}
                )
            )
            results[name] = {
                "seeds": seeds.tolist(),
                "mean_adopted_nodes": float(np.mean(totals)),
                "mean_adoption_share": float(np.mean(totals) / graph.vcount()),
                "std_adoption_share": float(np.std(totals) / graph.vcount()),
                "mean_cascade_steps": float(np.mean([len(c) for c in step_lists])),
            }
            log.info(
                "Difusi %-12s: adopti rata-rata %.2f%% dari node",
                name,
                100 * results[name]["mean_adoption_share"],
            )
        pd.concat(curves, ignore_index=True).to_csv(
            config.TABLES / "diffusion_curves.csv", index=False
        )
        summary = {
            "model": "independent cascade",
            "probability": probability,
            "seeds_per_strategy": config.DIFFUSION_SEEDS,
            "trials": trials,
            "strategies": results,
        }
        dump_json(config.TABLES / "diffusion_summary.json", summary)
    return summary


if __name__ == "__main__":
    run_diffusion()
