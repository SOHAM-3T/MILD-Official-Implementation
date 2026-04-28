import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

from utils.influence_features import weighted_edge_feature_importance


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize saved MILD metrics for reports and presentations")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--bias-mode", default="binary", choices=["binary", "weighted"])
    parser.add_argument("--compare-bias-modes", action="store_true", help="Draw binary vs weighted comparison charts")
    parser.add_argument("--prediction-file", default=None)
    parser.add_argument("--structure-file", default=None)
    parser.add_argument("--weighted-cascade-file", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "prediction_binary": base / "prediction_metrics_binary.json",
        "prediction_weighted": base / "prediction_metrics_weighted.json",
        "structure_binary": base / "structure_metrics_binary.json",
        "structure_weighted": base / "structure_metrics_weighted.json",
        "weighted_cascade": base / "cascade_biasatt_weighted.json",
        "output_dir": base / "figures",
    }


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_pairs(metric_dict: Dict[str, float], prefix: str) -> List[Tuple[int, float]]:
    pairs = []
    for key, value in metric_dict.items():
        if not key.startswith(prefix):
            continue
        try:
            pairs.append((int(key.split("@", 1)[1]), float(value)))
        except (IndexError, ValueError, TypeError):
            continue
    return sorted(pairs)


def draw_prediction_chart(prediction_data: Dict, output_path: Path, dataset: str, title_suffix: str):
    sections = [name for name in ("initial", "validation_best", "test") if isinstance(prediction_data.get(name), dict)]
    if not sections:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (prefix, title) in zip(axes, [("hit@", "Hit@K"), ("map@", "MAP@K")]):
        for section in sections:
            values = metric_pairs(prediction_data[section], prefix)
            if not values:
                continue
            ks, scores = zip(*values)
            ax.plot(ks, scores, marker="o", linewidth=2, label=section.replace("_", " ").title())
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_ylabel("Score")
        ax.set_xticks([10, 50, 100])
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend()

    fig.suptitle(f"{dataset} Prediction Metrics ({title_suffix})", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_structure_chart(structure_data: Dict, output_path: Path, dataset: str, title_suffix: str):
    scalar_metrics = {
        "Diffusion Pathway Accuracy": float(structure_data.get("diffusion_pathway_accuracy", 0.0)),
        "Key Interaction Accuracy": float(structure_data.get("key_interaction_accuracy", 0.0)),
        "Close Fraction": float(structure_data.get("graph_distance", {}).get("close_fraction", 0.0)),
    }
    graph_distance_mean = float(structure_data.get("graph_distance", {}).get("mean", 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(list(scalar_metrics.keys()), list(scalar_metrics.values()), color=["#3b82f6", "#10b981", "#f59e0b"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Structure Quality Summary")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].grid(axis="y", alpha=0.3, linestyle="--")

    axes[1].bar(["Graph Distance Mean"], [graph_distance_mean], color="#ef4444")
    axes[1].set_ylim(0, max(1.0, graph_distance_mean * 1.2 + 0.05))
    axes[1].set_ylabel("Distance")
    axes[1].set_title("Predicted vs Social Graph Distance")
    axes[1].grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle(f"{dataset} Structure Metrics ({title_suffix})", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_prediction_comparison(binary_data: Dict, weighted_data: Dict, output_path: Path, dataset: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (prefix, title) in zip(axes, [("hit@", "Hit@K Test Comparison"), ("map@", "MAP@K Test Comparison")]):
        for label, data in [("Binary", binary_data), ("Weighted", weighted_data)]:
            values = metric_pairs(data.get("test", {}), prefix)
            if not values:
                continue
            ks, scores = zip(*values)
            ax.plot(ks, scores, marker="o", linewidth=2, label=label)
        ax.set_xlabel("K")
        ax.set_ylabel("Score")
        ax.set_xticks([10, 50, 100])
        ax.set_title(title)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend()

    fig.suptitle(f"{dataset} Binary vs Weighted Prediction", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_structure_comparison(binary_data: Dict, weighted_data: Dict, output_path: Path, dataset: str):
    metric_names = [
        "diffusion_pathway_accuracy",
        "key_interaction_accuracy",
        "graph_distance.mean",
        "graph_distance.close_fraction",
    ]
    labels = ["Pathway Accuracy", "Key Interaction", "Graph Distance Mean", "Close Fraction"]
    binary_values = [
        float(binary_data.get("diffusion_pathway_accuracy", 0.0)),
        float(binary_data.get("key_interaction_accuracy", 0.0)),
        float(binary_data.get("graph_distance", {}).get("mean", 0.0)),
        float(binary_data.get("graph_distance", {}).get("close_fraction", 0.0)),
    ]
    weighted_values = [
        float(weighted_data.get("diffusion_pathway_accuracy", 0.0)),
        float(weighted_data.get("key_interaction_accuracy", 0.0)),
        float(weighted_data.get("graph_distance", {}).get("mean", 0.0)),
        float(weighted_data.get("graph_distance", {}).get("close_fraction", 0.0)),
    ]

    x = range(len(metric_names))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([idx - 0.18 for idx in x], binary_values, width=0.36, label="Binary", color="#3b82f6")
    ax.bar([idx + 0.18 for idx in x], weighted_values, width=0.36, label="Weighted", color="#10b981")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=10)
    ax.set_title(f"{dataset} Binary vs Weighted Structure Metrics")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_feature_importance(weighted_records: List[Dict], output_path: Path, dataset: str):
    importance = weighted_edge_feature_importance(weighted_records)
    if not importance:
        return

    keys = list(importance.keys())
    values = [importance[key] for key in keys]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(keys, values, color="#8b5cf6")
    ax.set_title(f"{dataset} Weighted Edge Feature Contribution")
    ax.set_ylabel("Average Feature Score")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    output_dir = Path(args.output_dir) if args.output_dir else paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.compare_bias_modes:
        binary_prediction = load_json(paths["prediction_binary"])
        weighted_prediction = load_json(paths["prediction_weighted"])
        binary_structure = load_json(paths["structure_binary"])
        weighted_structure = load_json(paths["structure_weighted"])
        draw_prediction_comparison(binary_prediction, weighted_prediction, output_dir / "prediction_comparison_binary_vs_weighted.png", args.dataset)
        draw_structure_comparison(binary_structure, weighted_structure, output_dir / "structure_comparison_binary_vs_weighted.png", args.dataset)
        print(f"saved prediction comparison plot to {output_dir / 'prediction_comparison_binary_vs_weighted.png'}")
        print(f"saved structure comparison plot to {output_dir / 'structure_comparison_binary_vs_weighted.png'}")
    else:
        mode = args.bias_mode
        prediction_default = paths[f"prediction_{mode}"]
        structure_default = paths[f"structure_{mode}"]
        prediction_path = Path(args.prediction_file) if args.prediction_file else prediction_default
        structure_path = Path(args.structure_file) if args.structure_file else structure_default

        if prediction_path.exists():
            prediction_data = load_json(prediction_path)
            draw_prediction_chart(prediction_data, output_dir / f"prediction_metrics_{mode}.png", args.dataset, mode.title())
            print(f"saved prediction plot to {output_dir / f'prediction_metrics_{mode}.png'}")
        else:
            print(f"prediction metrics file not found: {prediction_path}")

        if structure_path.exists():
            structure_data = load_json(structure_path)
            draw_structure_chart(structure_data, output_dir / f"structure_metrics_{mode}.png", args.dataset, mode.title())
            print(f"saved structure plot to {output_dir / f'structure_metrics_{mode}.png'}")
        else:
            print(f"structure metrics file not found: {structure_path}")

    weighted_cascade_path = Path(args.weighted_cascade_file) if args.weighted_cascade_file else paths["weighted_cascade"]
    if weighted_cascade_path.exists():
        weighted_records = load_json(weighted_cascade_path)
        draw_feature_importance(weighted_records, output_dir / "weighted_feature_contribution.png", args.dataset)
        print(f"saved feature contribution plot to {output_dir / 'weighted_feature_contribution.png'}")


if __name__ == "__main__":
    main()
