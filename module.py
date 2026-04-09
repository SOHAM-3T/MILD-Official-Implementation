import torch.nn as nn
from torch_geometric.nn import GATConv

from TrmBlock import PositionEmbedding, TrmEncoder


class GraphEncoder(nn.Module):
    """Graph encoder over the social network."""

    def __init__(self, args):
        super().__init__()
        self.gnn = GATConv(args.dim, args.dim, heads=1, dropout=args.dropout)
        self.batch_norm = nn.BatchNorm1d(args.dim)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, feature, graph):
        if graph is None:
            return feature
        x = self.gnn(feature, graph.edge_index)
        x = self.batch_norm(x)
        return self.dropout(x)


class CascadeEncoder(nn.Module):
    """Transformer encoder for cascade sequences."""

    def __init__(self, args):
        super().__init__()
        self.biasAttn = args.biasAttn
        self.position_embedding = PositionEmbedding(args)
        self.encoder = TrmEncoder(
            input_size=args.dim,
            n_heads=args.n_heads,
            attn_mask_rate=args.attn_mask_rate,
            alpha=args.alpha,
        )
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, seq_h, pad_mask, attn_bias, return_attention=False):
        if not self.biasAttn:
            attn_bias = None

        seq_h = seq_h + self.position_embedding(seq_h)
        if return_attention:
            encoded, attn_weights = self.encoder(
                self.dropout(seq_h),
                seq_h,
                seq_h,
                pad_mask,
                attn_bias,
                return_attention=True,
            )
            return self.dropout(encoded), attn_weights

        encoded = self.encoder(self.dropout(seq_h), seq_h, seq_h, pad_mask, attn_bias)
        return self.dropout(encoded)
