import argparse
import torch
import logging
import random
import numpy as np
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The clean implementation.")

    # Basic settings
    parser.add_argument("--seed", type=int, default=21, help="Random seed")
    parser.add_argument('--dropout', type=float, default=0.3, help="Dropout ratio")
    
    # Model architecture
    parser.add_argument('--dim', type=int, default=256, help="Dimension of embeddings")
    parser.add_argument('--n_heads', type=int, default=6, help="Number of attention heads")

    # Training settings
    parser.add_argument('--max_epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--learning_rate', type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument('--n_warmup_steps', type=int, default=200, help="Number of warmup steps")
    parser.add_argument('--print_steps', type=int, default=40, help="Steps between logging training metrics")
    
    # Data settings
    parser.add_argument('--dataset', type=str, default='News', choices=['News', 'Weibo'], help="Dataset to use")
    parser.add_argument('--batch_size', type=int, default=8, help="Training batch size")
    parser.add_argument('--val_batch_size', type=int, default=8, help="Validation batch size")
    parser.add_argument('--test_batch_size', type=int, default=8, help="Testing batch size")
    parser.add_argument('--max_len', type=int, default=200, help="Maximum cascade length")
    parser.add_argument('--preEmbedding', type=bool, default=False, help="Use pre-embedding")
    parser.add_argument('--biasAttn', type=bool, default=True, help="Use attn bias as influence")
    parser.add_argument('--mask_rate', type=float, default=0.0, help="Cascade Mask")
    parser.add_argument('--attn_mask_rate', type=float, default=0.0, help="Cascade Mask")

    # Evaluation settings
    parser.add_argument('--metric_k', type=List[int], default=[10, 50, 100], help="K values for metrics")
    
    # Checkpoint settings
    parser.add_argument('--saved_model_path', type=str, default='checkpoint/', help="Path to save models")
    parser.add_argument('--ckpt_file', type=str, default='checkpoint/model_.bin', help="Checkpoint file path")
    parser.add_argument('--best_score', type=float, default=0.0, help="Best score threshold for saving")

    return parser.parse_args()


def setup(args: argparse.Namespace) -> logging.Logger:
    logger = setup_logging()
    setup_device(args)
    setup_seed(args)
    setup_dataset(args)
    return logger


def setup_device(args: argparse.Namespace) -> None:
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.n_gpu = torch.cuda.device_count()


def setup_seed(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=logging.INFO
    )
    return logging.getLogger(__name__)


def setup_dataset(args: argparse.Namespace) -> None:
    # Dataset size configurations
    dataset_sizes = {
        'Weibo': 31061,
        'News': 10255
    }
    
    if args.dataset not in dataset_sizes:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # Add padding tokens [PAD]=0
    args.user_num = dataset_sizes[args.dataset] + 1
    
    # Set dataset paths
    base_path = f'dataset/{args.dataset}'
    args.graphPath = f'{base_path}/graph.txt'
    args.cascade_path = f'{base_path}/cascade_biasatt.json'
    args.cascade_train_path = f'{base_path}/cascade_train.json'


def trans_to_cuda(variable: torch.Tensor) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return variable.to(device) if torch.cuda.is_available() else variable
