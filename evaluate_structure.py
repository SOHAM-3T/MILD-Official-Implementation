import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from dataLoader import cascade_start_time, temporal_split_indices
from utils.config import save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate diffusion influence graph structure quality")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--bias-mode", default="binary", choices=["binary", "weighted"])
    parser.add_argument("--cascade-file", default=None)
    parser.add_argument("--graph-file", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--split-ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--key-threshold", type=int, default=1, help="Minimum historical count to treat an edge as key")
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "cascade": base / "cascade_biasatt.json",
        "weighted_cascade": base / "cascade_biasatt_weighted.json",
        "graph": base / "graph.txt",
        "output_binary": base / "structure_metrics_binary.json",
        "output_weighted": base / "structure_metrics_weighted.json",
    }


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_graph_edges(path: Path):
    edges = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            src, tgt = line.split("\t")[:2]
            edges.add((src, tgt))
    return edges


def avg_or_zero(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def record_edges(record: Dict, bias_mode: str):
    if bias_mode == "weighted":
        return [tuple((str(edge.get("src")), str(edge.get("tgt")))) for edge in record.get("bias_att_weighted", [])]
    return [tuple(map(str, edge)) for edge in record.get("bias_att", [])]


def diffusion_pathway_accuracy(records: List[Dict], bias_mode: str) -> float:
    accuracies = []
    for record in records:
        gt_edges = {tuple(map(str, edge)) for edge in record.get("gt", [])}
        if not gt_edges:
            continue
        pred_edges = set(record_edges(record, bias_mode))
        accuracies.append(len(pred_edges & gt_edges) / len(gt_edges))
    return avg_or_zero(accuracies)


def key_interaction_accuracy(records: List[Dict], split_ratio: Sequence[float], key_threshold: int, bias_mode: str) -> float:
    split_indices = temporal_split_indices(records, split_ratio)
    history_records = [records[idx] for idx in split_indices["train"]]
    future_records = [records[idx] for idx in split_indices["test"] or split_indices["val"]]

    history_counter = Counter()
    for record in history_records:
        history_counter.update(tuple(map(str, edge)) for edge in record.get("gt", []))
        history_counter.update(record_edges(record, bias_mode))

    accuracies = []
    for record in future_records:
        target_edges = {
            tuple(map(str, edge))
            for edge in record.get("gt", [])
            if history_counter.get(tuple(map(str, edge)), 0) >= key_threshold
        }
        if not target_edges:
            continue
        pred_edges = set(record_edges(record, bias_mode))
        accuracies.append(len(pred_edges & target_edges) / len(target_edges))
    return avg_or_zero(accuracies)


def induced_social_edges(cascade: Sequence[int], social_edges):
    cascade_ids = {str(user_id) for user_id in cascade}
    return {edge for edge in social_edges if edge[0] in cascade_ids and edge[1] in cascade_ids}


def adjacency_vector(cascade: Sequence[int], edges, edge_weights=None) -> torch.Tensor:
    ordered = [str(user_id) for user_id in cascade]
    lookup = {user_id: idx for idx, user_id in enumerate(ordered)}
    adj = torch.zeros((len(ordered), len(ordered)), dtype=torch.float32)
    for src, tgt in edges:
        if src in lookup and tgt in lookup:
            weight = 1.0 if edge_weights is None else float(edge_weights.get((src, tgt), 0.0))
            adj[lookup[src], lookup[tgt]] = weight
    return adj.reshape(-1)


def cosine_distance_summary(records: List[Dict], social_edges, bias_mode: str) -> Dict[str, float]:
    distances = []
    for record in records:
        cascade = record["cascade"]
        pred_edges = set(record_edges(record, bias_mode))
        edge_weights = None
        if bias_mode == "weighted":
            edge_weights = {
                (str(edge.get("src")), str(edge.get("tgt"))): float(edge.get("weight", 0.0))
                for edge in record.get("bias_att_weighted", [])
            }
        social_subgraph = induced_social_edges(cascade, social_edges)
        pred_vec = adjacency_vector(cascade, pred_edges, edge_weights=edge_weights)
        social_vec = adjacency_vector(cascade, social_subgraph)
        if pred_vec.norm() == 0 or social_vec.norm() == 0:
            continue
        similarity = torch.dot(pred_vec, social_vec) / (pred_vec.norm() * social_vec.norm())
        distances.append(float(1.0 - similarity))
    return {
        "mean": avg_or_zero(distances),
        "count": len(distances),
        "close_fraction": avg_or_zero([1.0 if distance < 0.5 else 0.0 for distance in distances]),
    }


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    default_cascade = paths["weighted_cascade"] if args.bias_mode == "weighted" else paths["cascade"]
    cascade_path = Path(args.cascade_file) if args.cascade_file else default_cascade
    graph_path = Path(args.graph_file) if args.graph_file else paths["graph"]
    default_output = paths["output_weighted"] if args.bias_mode == "weighted" else paths["output_binary"]
    output_path = Path(args.output) if args.output else default_output

    records = load_json(cascade_path)
    records = sorted(records, key=cascade_start_time)
    social_edges = load_graph_edges(graph_path)

    summary = {
        "bias_mode": args.bias_mode,
        "diffusion_pathway_accuracy": diffusion_pathway_accuracy(records, args.bias_mode),
        "key_interaction_accuracy": key_interaction_accuracy(records, args.split_ratio, args.key_threshold, args.bias_mode),
        "graph_distance": cosine_distance_summary(records, social_edges, args.bias_mode),
        "num_records": len(records),
    }
    save_json(summary, str(output_path))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
