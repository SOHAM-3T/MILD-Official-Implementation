import torch.nn as nn
from torch_geometric.nn import GATConv
from TrmBlock import TrmEncoder, PositionEmbedding


class GraphEncoder(nn.Module):
    """Graph encoder is a hot-swappable module."""
    
    
    def __init__(self, args):
        super(GraphEncoder, self).__init__()
        self.dim = args.dim
        self.dropout = args.dropout
        
        self.gnn = GATConv(self.dim, self.dim, heads=1, dropout=self.dropout)

        self.drop = nn.Dropout(self.dropout)
        self.batch_norm = nn.BatchNorm1d(self.dim)

    def forward(self, feature, Graph):
        x = self.gnn(feature, Graph.edge_index)        
        x = self.batch_norm(x)
        return x


class CascadeEncoder(nn.Module):
    """Encoder for cascade sequences using transformer architecture."""
    
    def __init__(self, args):
        super(CascadeEncoder, self).__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.biasAttn = args.biasAttn
        
        # Transformer components
        self.PE = PositionEmbedding(args)
        self.Encoder = TrmEncoder(input_size=args.dim, n_heads=self.n_heads, attn_mask_rate=args.attn_mask_rate)
        self.drop = nn.Dropout(args.dropout)

    def forward(self, seq_h, pad_mask, attn_bias, return_attention=False):
        if not self.biasAttn: attn_bias = None

        seq_h = seq_h + self.PE(seq_h)
        if return_attention:
            seq_h, attn_weights = self.Encoder(self.drop(seq_h), seq_h, seq_h, pad_mask, attn_bias, return_attention=True)
            return self.drop(seq_h), attn_weights
        else:
            seq_h = self.Encoder(self.drop(seq_h), seq_h, seq_h, pad_mask, attn_bias)
            return self.drop(seq_h)
