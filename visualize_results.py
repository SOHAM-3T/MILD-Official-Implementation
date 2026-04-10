import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize saved MILD metrics for reports and presentations")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--prediction-file", default=None)
    parser.add_argument("--structure-file", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "prediction": base / "prediction_metrics.json",
        "structure": base / "structure_metrics.json",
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


def draw_prediction_chart(prediction_data: Dict, output_path: Path, dataset: str):
    sections = [name for name in ("initial", "validation_best", "test") if isinstance(prediction_data.get(name), dict)]
    if not sections:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    chart_config = [("hit@", "Hit@K"), ("map@", "MAP@K")]

    for ax, (prefix, title) in zip(axes, chart_config):
        plotted = False
        for section in sections:
            values = metric_pairs(prediction_data[section], prefix)
            if not values:
                continue
            ks, scores = zip(*values)
            ax.plot(ks, scores, marker="o", linewidth=2, label=section.replace("_", " ").title())
            plotted = True
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_ylabel("Score")
        ax.set_xticks([10, 50, 100])
        ax.grid(alpha=0.3, linestyle="--")
        if plotted:
            ax.legend()

    fig.suptitle(f"{dataset} Prediction Metrics", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_structure_chart(structure_data: Dict, output_path: Path, dataset: str):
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

    fig.suptitle(f"{dataset} Structure Metrics", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    prediction_path = Path(args.prediction_file) if args.prediction_file else paths["prediction"]
    structure_path = Path(args.structure_file) if args.structure_file else paths["structure"]
    output_dir = Path(args.output_dir) if args.output_dir else paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    if prediction_path.exists():
        prediction_data = load_json(prediction_path)
        draw_prediction_chart(prediction_data, output_dir / "prediction_metrics.png", args.dataset)
        print(f"saved prediction plot to {output_dir / 'prediction_metrics.png'}")
    else:
        print(f"prediction metrics file not found: {prediction_path}")

    if structure_path.exists():
        structure_data = load_json(structure_path)
        draw_structure_chart(structure_data, output_dir / "structure_metrics.png", args.dataset)
        print(f"saved structure plot to {output_dir / 'structure_metrics.png'}")
    else:
        print(f"structure metrics file not found: {structure_path}")


if __name__ == "__main__":
    main()
