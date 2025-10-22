import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F


class TrmEncoder(nn.Module):
    """Transformer encoder with multi-head attention."""
    
    def __init__(self, input_size, d_k=None, d_v=None, n_heads=4, is_layer_norm=True, attn_dropout=0.1, attn_mask_rate=0.0):
        super(TrmEncoder, self).__init__()
        self.n_heads = n_heads
        self.d_k = input_size // n_heads if d_k is None else d_k
        self.d_v = input_size // n_heads if d_v is None else d_v
        self.is_layer_norm = is_layer_norm

        self.attn_mask_rate = attn_mask_rate
        
        # Layer normalization
        if is_layer_norm:
            self.layer_norm = nn.LayerNorm(normalized_shape=input_size)
        
        # Attention parameters
        self.W_q = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_k = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_v = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_v))
        self.W_o = nn.Parameter(torch.Tensor(self.d_v * n_heads, input_size))
        
        # Feed-forward network
        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, input_size)
        
        self.dropout = nn.Dropout(attn_dropout)
        self.__init_weights__()

    def __init_weights__(self):
        """Initialize weights using Xavier normal initialization."""
        init.xavier_normal_(self.W_q)
        init.xavier_normal_(self.W_k)
        init.xavier_normal_(self.W_v)
        init.xavier_normal_(self.W_o)
        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)

    def FFN(self, X):
        """Feed-forward network with ReLU activation."""
        output = self.linear2(F.relu(self.linear1(X)))
        return self.dropout(output)
    
    def attention_mask(self, attn_weight, mask_rate):
        batch_size, seq_len, _ = attn_weight.size()

        n_elements = seq_len * seq_len
        n_to_mask = int(n_elements * mask_rate)

        batch_indices = torch.rand(batch_size, n_elements).argsort(dim=1)[:, :n_to_mask]
        row_indices = batch_indices // seq_len
        col_indices = batch_indices % seq_len
        mask = torch.ones_like(attn_weight, dtype=torch.bool)

        batch_idx = torch.arange(batch_size, device=attn_weight.device).view(-1,1).expand(-1, n_to_mask)
        mask[batch_idx, row_indices, col_indices] = False
        mask_attn = attn_weight.masked_fill(~mask, -2 ** 32 + 1)
        return mask_attn

    def scaled_dot_product_attention(self, Q, K, V, attn_mask, attn_bias, epsilon=1e-6):
        """Scaled dot-product attention mechanism."""
        temperature = self.d_k ** 0.5
        Q_K = torch.einsum("bqd,bkd->bqk", Q, K) / (temperature + epsilon)
        
        # Apply masks
        pad_mask = attn_mask.unsqueeze(dim=-1).expand(-1, -1, K.size(1))
        attn_mask = torch.triu(torch.ones(pad_mask.size()), diagonal=1).bool().cuda()
        mask_ = attn_mask + pad_mask
        Q_K = Q_K.masked_fill(mask_, -2 ** 32 + 1)

        if hasattr(self, 'attn_mask_rate') and self.attn_mask_rate > 0:
            Q_K = self.attention_mask(Q_K, self.attn_mask_rate)

        # Apply attention bias if provided
        if attn_bias is not None:
            attn_bias = attn_bias.masked_fill(mask_, -2 ** 32 + 1)
            attn_weight = F.softmax(Q_K, dim=-1) + F.softmax(attn_bias, dim=-1)
        else:
            attn_weight = F.softmax(Q_K, dim=-1)
        
        attn_weight = self.dropout(attn_weight)
        return attn_weight @ V

    def multi_head_attention(self, Q, K, V, mask, bias):
        """Multi-head attention mechanism."""
        bsz, q_len, _ = Q.size()
        
        # Linear projections and reshape
        Q_ = Q.matmul(self.W_q).view(bsz, q_len, self.n_heads, self.d_k)
        K_ = K.matmul(self.W_k).view(bsz, q_len, self.n_heads, self.d_k)
        V_ = V.matmul(self.W_v).view(bsz, q_len, self.n_heads, self.d_v)
        
        # Reshape for attention computation
        Q_ = Q_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        K_ = K_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        V_ = V_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_v)
        
        # Prepare masks
        mask = mask.unsqueeze(dim=1).expand(-1, self.n_heads, -1).reshape(-1, mask.size(-1))
        if bias is not None:
            bias = bias.unsqueeze(dim=1).expand(-1, self.n_heads, -1, -1)
            bias = bias.reshape(-1, mask.size(-1), mask.size(-1))
        
        # Compute attention
        V_att = self.scaled_dot_product_attention(Q_, K_, V_, mask, bias)
        V_att = V_att.view(bsz, self.n_heads, q_len, self.d_v)
        V_att = V_att.permute(0, 2, 1, 3).contiguous().view(bsz, q_len, self.n_heads * self.d_v)
        
        return self.dropout(V_att.matmul(self.W_o))

    def forward(self, Q, K, V, mask, bias=None):
        """Forward pass of the transformer encoder."""
        V_att = self.multi_head_attention(Q, K, V, mask, bias)
        
        if self.is_layer_norm:
            X = self.layer_norm(Q + V_att)
            output = self.layer_norm(self.FFN(X) + X)
        else:
            X = Q + V_att
            output = self.FFN(X) + X
        return output


class PositionEmbedding(nn.Module):
    """Positional embedding for transformer architecture."""
    
    def __init__(self, args):
        super(PositionEmbedding, self).__init__()
        self.dim = args.dim
        self.pos_embed = nn.Embedding(num_embeddings=args.max_len+1, embedding_dim=self.dim)
        self.Drop = nn.Dropout(args.dropout)

    def forward(self, seq_h):
        position_ids = torch.arange(0, seq_h.size(1), dtype=torch.long).cuda()
        position_ids = position_ids.unsqueeze(0).view(-1, seq_h.size(1))
        pe = self.pos_embed(position_ids).repeat(seq_h.size(0), 1, 1)
        return self.Drop(pe)
