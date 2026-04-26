import argparse
import json
import logging
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch


DATASET_SIZES: Dict[str, int] = {
    "Weibo": 31061,
    "News": 10255,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MILD implementation")

    # Basic settings
    parser.add_argument("--seed", type=int, default=21, help="Random seed")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout ratio")
    parser.add_argument("--dataset", type=str, default="News", choices=sorted(DATASET_SIZES), help="Dataset to use")
    parser.add_argument("--device", type=str, default=None, help="Device override, e.g. cpu, cuda, cuda:0")

    # Model architecture
    parser.add_argument("--dim", type=int, default=256, help="Dimension of embeddings")
    parser.add_argument("--n_heads", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--alpha", type=float, default=1.0, help="Influence-bias strength in attention logits")
    parser.add_argument("--preEmbedding", action="store_true", help="Use externally supplied user embeddings")
    parser.add_argument("--biasAttn", type=lambda x: str(x).lower() != "false", default=True, help="Use influence bias in attention")
    parser.add_argument("--bias_mode", type=str, default="binary", choices=["binary", "weighted"], help="Bias source mode")
    parser.add_argument("--weighted_cascade_path", type=str, default=None, help="Optional weighted cascade file override")
    parser.add_argument("--results_suffix", type=str, default=None, help="Optional suffix override for metrics outputs")
    parser.add_argument("--pretrain_source", type=str, default="train", choices=["train", "biasatt"],
                        help="Data source for pretraining: 'train' uses cascade_train.json, 'biasatt' uses cascade_biasatt.json (matches fine-tuning data)")

    # Training settings
    parser.add_argument("--max_epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--n_warmup_steps", type=int, default=200, help="Number of warmup steps")
    parser.add_argument("--print_steps", type=int, default=40, help="Steps between logging training metrics")
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--val_batch_size", type=int, default=8, help="Validation batch size")
    parser.add_argument("--test_batch_size", type=int, default=8, help="Testing batch size")
    parser.add_argument("--max_len", type=int, default=200, help="Maximum cascade length")
    parser.add_argument("--mask_rate", type=float, default=0.0, help="Cascade token masking ratio")
    parser.add_argument("--attn_mask_rate", type=float, default=0.0, help="Random attention-logit masking ratio")
    parser.add_argument("--early_stop_patience", type=int, default=3, help="Early stopping patience")

    # Evaluation settings
    parser.add_argument("--metric_k", nargs="+", type=int, default=[10, 50, 100], help="K values for ranking metrics")
    parser.add_argument("--split_ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1], help="Temporal split ratio train/val/test")

    # Checkpoint settings
    parser.add_argument("--saved_model_path", type=str, default="checkpoint", help="Path to save models")
    parser.add_argument("--best_score", type=float, default=0.0, help="Best score threshold for saving")
    parser.add_argument("--load_checkpoint", type=str, default=None, help="Optional checkpoint path override")
    parser.add_argument("--save_results", action="store_true", help="Persist evaluation metrics as JSON")

    return parser.parse_args()


def setup(args: argparse.Namespace) -> logging.Logger:
    logger = setup_logging()
    setup_device(args)
    setup_seed(args)
    setup_dataset(args)
    return logger


def setup_device(args: argparse.Namespace) -> None:
    if args.device:
        args.device = str(args.device)
    else:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0


def setup_seed(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    return logging.getLogger(__name__)


def setup_dataset(args: argparse.Namespace) -> None:
    if args.dataset not in DATASET_SIZES:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    args.user_num = DATASET_SIZES[args.dataset] + 1
    base_path = Path("dataset") / args.dataset
    prompt_dir = base_path / "prompt"

    args.base_path = str(base_path)
    args.graphPath = str(base_path / "graph.txt")
    args.cooccurrence_path = str(base_path / "cooccurance_edges.txt")
    args.profile_path = str(base_path / "augmented_user_profile.json")
    args.filtered_tweets_path = str(base_path / "filtered_tweets.json")
    args.gt_path = str(base_path / "gt.json")
    args.prompt_path = str(prompt_dir / "our_path_w_all.json")
    args.cascade_path = str(base_path / "cascade_biasatt.json")
    args.default_weighted_cascade_path = str(base_path / "cascade_biasatt_weighted.json")
    args.weighted_cascade_path = args.weighted_cascade_path or args.default_weighted_cascade_path
    args.cascade_train_path = str(base_path / "cascade_train.json")
    # When pretrain_source is 'biasatt', pretraining uses the same cascades as fine-tuning
    # to avoid the data-mismatch problem where pretrained embeddings don't transfer.
    if args.pretrain_source == "biasatt":
        if args.bias_mode == "weighted":
            args.pretrain_data_path = args.weighted_cascade_path
        else:
            args.pretrain_data_path = args.cascade_path
    else:
        args.pretrain_data_path = args.cascade_train_path
    args.split_file = str(base_path / "temporal_split.json")
    suffix = args.results_suffix or args.bias_mode
    args.prediction_metrics_path = str(base_path / f"prediction_metrics_{suffix}.json")
    args.structure_metrics_path = str(base_path / f"structure_metrics_{suffix}.json")


def trans_to_device(variable: torch.Tensor, device: str) -> torch.Tensor:
    return variable.to(torch.device(device))


def save_json(data, file_path: str) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
