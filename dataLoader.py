import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

try:
    from torch_geometric.data import Data
except ImportError:  # pragma: no cover - optional until training deps are installed
    Data = None

from utils.influence_features import parse_timestamp
from utils.config import save_json, trans_to_device


def cascade_start_time(record: Dict) -> datetime:
    if record.get("timestamp"):
        return parse_timestamp(record["timestamp"][0])
    if record.get("post time"):
        return parse_timestamp(record["post time"])
    raise ValueError("Unable to infer cascade start time")


def temporal_split_indices(records: Sequence[Dict], ratios: Sequence[float]) -> Dict[str, List[int]]:
    if len(ratios) != 3:
        raise ValueError("split_ratio must contain three values")

    ordered_indices = sorted(range(len(records)), key=lambda idx: cascade_start_time(records[idx]))
    total = len(ordered_indices)
    if total == 0:
        return {"train": [], "val": [], "test": []}

    train_end = int(total * ratios[0])
    val_end = train_end + int(total * ratios[1])

    if train_end <= 0:
        train_end = max(1, total - 2)
    if val_end <= train_end:
        val_end = min(total - 1, train_end + 1)
    if val_end >= total:
        val_end = total - 1

    train_idx = ordered_indices[:train_end]
    val_idx = ordered_indices[train_end:val_end]
    test_idx = ordered_indices[val_end:]

    if not val_idx and len(test_idx) > 1:
        val_idx = test_idx[:1]
        test_idx = test_idx[1:]
    if not test_idx and val_idx:
        test_idx = val_idx[-1:]
        val_idx = val_idx[:-1]

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def save_temporal_split(args, split_indices: Dict[str, List[int]]) -> None:
    save_json(split_indices, args.split_file)


def build_dataloader(dataset, batch_size: int, training: bool) -> DataLoader:
    sampler = RandomSampler(dataset) if training else SequentialSampler(dataset)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=torch.cuda.is_available())


def load_records(data_path: str) -> List[Dict]:
    with open(data_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def pretrain_dataloaders(args):
    data_path = getattr(args, "pretrain_data_path", args.cascade_train_path)
    dataset = CascadeData(args, data_path)
    split_indices = temporal_split_indices(dataset.cascade_data, args.split_ratio)
    save_temporal_split(args, split_indices)

    train_dataset = Subset(dataset, split_indices["train"])
    val_dataset = Subset(dataset, split_indices["val"] or split_indices["test"])
    test_dataset = Subset(dataset, split_indices["test"] or split_indices["val"])

    return (
        build_dataloader(train_dataset, args.batch_size, training=True),
        build_dataloader(val_dataset, args.val_batch_size, training=False),
        build_dataloader(test_dataset, args.test_batch_size, training=False),
    )


def tuning_dataloaders(args):
    cascade_path = args.weighted_cascade_path if args.bias_mode == "weighted" else args.cascade_path
    dataset = CascadeData(args, cascade_path)
    split_indices = temporal_split_indices(dataset.cascade_data, args.split_ratio)
    save_temporal_split(args, split_indices)

    train_dataset = Subset(dataset, split_indices["train"])
    val_dataset = Subset(dataset, split_indices["val"])
    test_dataset = Subset(dataset, split_indices["test"])

    return (
        build_dataloader(train_dataset, args.batch_size, training=True),
        build_dataloader(val_dataset, args.val_batch_size, training=False),
        build_dataloader(test_dataset, args.test_batch_size, training=False),
    )


class CascadeData(Dataset):
    def __init__(self, args, data_path: str):
        self.max_len = args.max_len
        self.pad_token = 0
        self.seed = args.seed
        self.mask_rate = args.mask_rate
        self.cascade_data = load_records(data_path)

    def __len__(self) -> int:
        return len(self.cascade_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.cascade_data[idx]
        cascade = record["cascade"]
        if self.mask_rate > 0:
            cascade = cascade_mask(cascade, self.mask_rate, self.seed)

        cas_raw = cascade[: self.max_len + 1]
        attn_matrix = get_attn_matrix(record, self.max_len)
        cas_raw = torch.tensor(cas_raw, dtype=torch.long).squeeze()
        cascade_tensor = pad_1d_tensor(cas_raw, self.max_len + 1, pad_value=self.pad_token)

        return {"cascade": cascade_tensor, "bias": attn_matrix}


def process_batch(args, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
    cas_pad = data["cascade"]
    cascade = trans_to_device(cas_pad[:, :-1], args.device)
    cas_mask = trans_to_device(cascade == 0, args.device)
    label = trans_to_device(cas_pad[:, 1:].contiguous().view(-1), args.device)
    label_mask = trans_to_device(get_previous_user_mask(cascade, args.user_num), args.device)
    bias = trans_to_device(data["bias"], args.device)
    return cascade, cas_mask, label, label_mask, bias


def get_attn_matrix(data: Dict, max_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
    attn_matrix = torch.zeros((max_len, max_len), dtype=torch.float, device=device or torch.device("cpu"))
    weighted_edges = data.get("bias_att_weighted")
    bias_att = weighted_edges if weighted_edges else data.get("bias_att")
    if not bias_att:
        return attn_matrix

    cascade = data["cascade"][:max_len]
    if len(cascade) < max_len:
        cascade = cascade + [0] * (max_len - len(cascade))

    lookup = {str(pid): idx for idx, pid in enumerate(cascade)}
    for edge in bias_att:
        if isinstance(edge, dict):
            src_id = str(edge.get("src"))
            tgt_id = str(edge.get("tgt"))
            weight = float(edge.get("weight", 0.0))
        else:
            src, tgt = edge
            src_id = str(src)
            tgt_id = str(tgt)
            weight = 1.0
        if src_id in lookup and tgt_id in lookup:
            i = lookup[src_id]
            j = lookup[tgt_id]
            attn_matrix[j, i] = max(attn_matrix[j, i].item(), weight)
    return attn_matrix


def load_social_graph(args) -> Optional[Data]:
    if Data is None:
        raise ImportError("torch_geometric is required to load the social graph. Install requirements.txt first.")
    graph_path = Path(args.graphPath)
    if not graph_path.exists():
        return None

    edges = []
    with graph_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            src, tgt = map(int, line.split("\t"))
            edges.append((src, tgt))

    if not edges:
        return None

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr = torch.ones(edge_index.size(1), dtype=torch.float)
    return Data(edge_index=edge_index, edge_attr=edge_attr)


def load_embeddings(file_path: str, device: Optional[str] = None) -> torch.Tensor:
    embeddings = torch.tensor(np.loadtxt(file_path)[:, 1:], dtype=torch.float32)
    if device is not None:
        embeddings = embeddings.to(torch.device(device))
    return embeddings


def get_previous_user_mask(seq: torch.Tensor, user_size: int) -> torch.Tensor:
    assert seq.dim() == 2
    batch_size, seq_len = seq.size()
    previous_mask = torch.tril(torch.ones((batch_size, seq_len, seq_len), device=seq.device))
    seqs = seq.repeat(1, 1, seq_len).view(batch_size, seq_len, seq_len)
    masked_seq = previous_mask * seqs.float()
    pad_column = torch.zeros(batch_size, seq_len, 1, device=seq.device)
    masked_seq = torch.cat([masked_seq, pad_column], dim=2)
    ans_tmp = torch.zeros(batch_size, seq_len, user_size, device=seq.device)
    return ans_tmp.scatter_(2, masked_seq.long(), float("-inf"))


def pad_1d_tensor(tensor: torch.Tensor, max_len: int, pad_value: int = 0) -> torch.Tensor:
    if len(tensor) < max_len:
        return F.pad(tensor, (0, max_len - len(tensor)), value=pad_value)
    return tensor[:max_len]


def cascade_mask(cascade: List[int], k: float, seed: int = 21) -> List[int]:
    if len(cascade) <= 20:
        return cascade
    rng = random.Random(seed)
    n_to_delete = int(len(cascade) * k)
    if n_to_delete == 0:
        return cascade
    delete_indices = set(rng.sample(range(len(cascade)), n_to_delete))
    return [x for i, x in enumerate(cascade) if i not in delete_indices]
