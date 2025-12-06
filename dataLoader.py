import json
import numpy as np
import random
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, random_split
from utils.config import trans_to_cuda
from typing import List, Tuple, Dict, Optional, Union
from pathlib import Path



def pretrain_dataloaders(args):
    train_dataset = CascadeData(args, args.cascade_train_path)
    val_dataset = CascadeData(args, args.cascade_path)  # Not use LLM-driven subgraphs.

    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(train_dataset),
            pin_memory=True
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            sampler=SequentialSampler(val_dataset),
            pin_memory=True
        )
    }
    
    return dataloaders['train'], dataloaders['val']


def tuning_dataloaders(args):
    dataset = CascadeData(args, args.cascade_path)
    lengths = [0.5, 0.5]
    train_dataset, test_dataset = random_split(dataset, lengths=lengths,
                                                            generator=torch.Generator().manual_seed(args.seed))

    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(train_dataset),
            pin_memory=True
        ),
        'test': DataLoader(
            test_dataset,
            batch_size=args.test_batch_size,
            sampler=SequentialSampler(test_dataset),
            pin_memory=True
        )
    }
    
    return dataloaders['train'],  dataloaders['test']


class CascadeData(Dataset):
    def __init__(self, args, data_path: str):

        self.max_len = args.max_len
        self.PAD = 0
        self.seed = args.seed
        self.device = args.device

        self.mask_rate = args.mask_rate

        with open(data_path, 'r', encoding='utf-8') as cas_file:
            self.cascade_data = json.load(cas_file)

    def __len__(self) -> int:
        return len(self.cascade_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cascade = self.cascade_data[idx]['cascade']
        if self.mask_rate > 0:
            cascade = cascade_mask(cascade, self.mask_rate, self.seed)
        cas_raw = cascade[:self.max_len + 1] if len(cascade) > self.max_len + 1 else cascade

        attn_matrix = get_attn_matrix(self.cascade_data[idx], self.max_len)
        cas_raw = torch.Tensor(cas_raw).long().squeeze()
        cascade = pad_1d_tensor(cas_raw, self.max_len + 1, pad_value=self.PAD)

        return {
            'cascade': cascade,
            'bias': attn_matrix
        }


def process_batch(args, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
    cas_pad = data['cascade']
    cascade = trans_to_cuda(cas_pad[:, :-1])
    cas_mask = trans_to_cuda((cascade == 0))
    label = trans_to_cuda(cas_pad[:, 1:]).contiguous().view(-1)
    label_mask = trans_to_cuda(get_previous_user_mask(cascade, args.user_num))
    bias = trans_to_cuda(data['bias'])
    
    return cascade, cas_mask, label, label_mask, bias


def get_attn_matrix(data: Dict, max_len: int, device: torch.device = torch.device('cpu')) -> torch.Tensor:
    attn_matrix = torch.zeros((max_len, max_len), dtype=torch.float, device=device)
    
    bias_att = data.get('bias_att')
    if bias_att is None:
        return attn_matrix

    cascade = data['cascade'][:max_len]
    if len(cascade) < max_len:
        cascade = cascade + [0] * (max_len - len(cascade))

    lookup = {str(pid): idx for idx, pid in enumerate(cascade)}
    
    for src, tgt in bias_att:
        if src in lookup and tgt in lookup:
            i, j = lookup[src], lookup[tgt]
            attn_matrix[j, i] = 1   # user j is influenced by user i

    return attn_matrix


def load_social_graph(args) -> Optional[Data]:
    graph_path = Path(args.graphPath)
    if not graph_path.exists():
        return None
        
    edges = []
    with open(graph_path, 'r') as handle:
        for line in handle:
            src, tgt = map(int, line.strip().split('\t'))
            edges.append((src, tgt))
            
    if not edges:
        return None
        
    edges_tensor = torch.LongTensor(edges).t()
    edge_weights = torch.ones(edges_tensor.size(1)).float()
    
    return Data(edge_index=edges_tensor, edge_attr=edge_weights)


def load_embeddings(file_path: str, device: torch.device = torch.device('cpu')) -> torch.Tensor:
    embeddings = np.loadtxt(file_path)[:, 1:]  # Skip ID column
    return torch.tensor(embeddings, dtype=torch.float32, device=device)


def get_previous_user_mask(seq: torch.Tensor, user_size: int) -> torch.Tensor:
    assert seq.dim() == 2
    batch_size, seq_len = seq.size()
    
    # Create triangular mask
    prev_shape = (batch_size, seq_len, seq_len)
    previous_mask = torch.tril(torch.ones(prev_shape, device=seq.device))
    
    # Expand sequence and apply mask
    seqs = seq.repeat(1, 1, seq_len).view(batch_size, seq_len, seq_len)
    masked_seq = previous_mask * seqs.float()
    
    # Add padding and create final mask
    PAD_tmp = torch.zeros(batch_size, seq_len, 1, device=seq.device)
    masked_seq = torch.cat([masked_seq, PAD_tmp], dim=2)
    
    ans_tmp = torch.zeros(batch_size, seq_len, user_size, device=seq.device)
    return ans_tmp.scatter_(2, masked_seq.long(), float('-inf'))


def pad_1d_tensor(tensor: torch.Tensor, max_len: int, pad_value: int = 0) -> torch.Tensor:
    if len(tensor) < max_len:
        return F.pad(tensor, (0, max_len - len(tensor)), value=pad_value)
    return tensor[:max_len]


def pad_2d_tensor(tensor: torch.Tensor, max_len: int, pad_value: int = 0) -> torch.Tensor:
    tensor = tensor.long().squeeze()
    if len(tensor) < max_len:
        return F.pad(tensor, (0, 0, 0, max_len - len(tensor)), value=pad_value)
    return tensor[:max_len]


def cascade_mask(cascade: list, k: float, seed: int = 21) -> list:
    if len(cascade) <= 20:
        return cascade
    if seed is not None:
        random.seed(seed)
    n_to_delete = int(len(cascade) * k)
    if n_to_delete == 0:
        return cascade
    # Randomly select indices to delete
    indices = list(range(len(cascade)))
    delete_indices = set(random.sample(indices, n_to_delete))
    # Keep elements whose indices are not in delete_indices
    masked_cascade = [x for i, x in enumerate(cascade) if i not in delete_indices]
    return masked_cascade
