import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


NEG_INF = -1e9


class TrmEncoder(nn.Module):
    """Transformer encoder with additive influence bias."""

    def __init__(
        self,
        input_size,
        d_k=None,
        d_v=None,
        n_heads=4,
        is_layer_norm=True,
        attn_dropout=0.1,
        attn_mask_rate=0.0,
        alpha=1.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = input_size // n_heads if d_k is None else d_k
        self.d_v = input_size // n_heads if d_v is None else d_v
        self.is_layer_norm = is_layer_norm
        self.attn_mask_rate = attn_mask_rate
        self.alpha = alpha

        if is_layer_norm:
            self.layer_norm = nn.LayerNorm(normalized_shape=input_size)

        self.W_q = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_k = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_v = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_v))
        self.W_o = nn.Parameter(torch.Tensor(self.d_v * n_heads, input_size))

        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, input_size)
        self.dropout = nn.Dropout(attn_dropout)
        self.__init_weights__()

    def __init_weights__(self):
        init.xavier_normal_(self.W_q)
        init.xavier_normal_(self.W_k)
        init.xavier_normal_(self.W_v)
        init.xavier_normal_(self.W_o)
        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)
        if self.linear1.bias is not None:
            init.zeros_(self.linear1.bias)
        if self.linear2.bias is not None:
            init.zeros_(self.linear2.bias)

    def FFN(self, x):
        return self.dropout(self.linear2(F.relu(self.linear1(x))))

    def attention_mask(self, logits, mask_rate):
        if mask_rate <= 0:
            return logits
        batch_size, seq_len, _ = logits.size()
        n_elements = seq_len * seq_len
        n_to_mask = int(n_elements * mask_rate)
        if n_to_mask <= 0:
            return logits

        masked_logits = logits.clone()
        batch_indices = torch.rand(batch_size, n_elements, device=logits.device).argsort(dim=1)[:, :n_to_mask]
        row_indices = batch_indices // seq_len
        col_indices = batch_indices % seq_len
        b_idx = torch.arange(batch_size, device=logits.device).view(-1, 1).expand(-1, n_to_mask)
        masked_logits[b_idx, row_indices, col_indices] = NEG_INF
        return masked_logits

    def build_attention_mask(self, padding_mask, seq_len):
        query_pad_mask = padding_mask.unsqueeze(-1).expand(-1, -1, seq_len)
        key_pad_mask = padding_mask.unsqueeze(1).expand(-1, seq_len, -1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=padding_mask.device, dtype=torch.bool),
            diagonal=1,
        )
        causal_mask = causal_mask.unsqueeze(0).expand(padding_mask.size(0), -1, -1)
        return query_pad_mask | key_pad_mask | causal_mask

    def scaled_dot_product_attention(self, q, k, v, mask, bias=None, return_attention=False):
        temperature = self.d_k ** 0.5
        logits = torch.einsum("bqd,bkd->bqk", q, k) / temperature
        logits = logits.masked_fill(mask, NEG_INF)

        if self.attn_mask_rate > 0:
            logits = self.attention_mask(logits, self.attn_mask_rate)
            logits = logits.masked_fill(mask, NEG_INF)

        if bias is not None:
            logits = logits + self.alpha * bias.masked_fill(mask, 0.0)

        attn_weight = F.softmax(logits, dim=-1)
        attn_weight = self.dropout(attn_weight)
        context = attn_weight @ v

        if return_attention:
            return context, attn_weight
        return context

    def multi_head_attention(self, q, k, v, mask, bias, return_attention=False):
        bsz, q_len, _ = q.size()

        q_ = q.matmul(self.W_q).view(bsz, q_len, self.n_heads, self.d_k)
        k_ = k.matmul(self.W_k).view(bsz, q_len, self.n_heads, self.d_k)
        v_ = v.matmul(self.W_v).view(bsz, q_len, self.n_heads, self.d_v)

        q_ = q_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        k_ = k_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        v_ = v_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_v)

        expanded_mask = mask.unsqueeze(1).expand(-1, self.n_heads, -1, -1).reshape(-1, q_len, q_len)
        expanded_bias = None
        if bias is not None:
            expanded_bias = bias.unsqueeze(1).expand(-1, self.n_heads, -1, -1).reshape(-1, q_len, q_len)

        if return_attention:
            v_att, attn_weight = self.scaled_dot_product_attention(
                q_,
                k_,
                v_,
                expanded_mask,
                expanded_bias,
                return_attention=True,
            )
        else:
            v_att = self.scaled_dot_product_attention(q_, k_, v_, expanded_mask, expanded_bias)
            attn_weight = None

        v_att = v_att.view(bsz, self.n_heads, q_len, self.d_v)
        v_att = v_att.permute(0, 2, 1, 3).contiguous().view(bsz, q_len, self.n_heads * self.d_v)
        output = self.dropout(v_att.matmul(self.W_o))

        if return_attention:
            attn_weight = attn_weight.view(bsz, self.n_heads, q_len, q_len)
            return output, attn_weight
        return output

    def forward(self, q, k, v, padding_mask, bias=None, return_attention=False):
        seq_len = q.size(1)
        attn_mask = self.build_attention_mask(padding_mask, seq_len)
        if return_attention:
            v_att, attn_weight = self.multi_head_attention(q, k, v, attn_mask, bias, return_attention=True)
        else:
            v_att = self.multi_head_attention(q, k, v, attn_mask, bias, return_attention=False)
            attn_weight = None

        if self.is_layer_norm:
            x = self.layer_norm(q + v_att)
            output = self.layer_norm(self.FFN(x) + x)
        else:
            x = q + v_att
            output = self.FFN(x) + x

        if return_attention:
            return output, attn_weight
        return output


class PositionEmbedding(nn.Module):
    """Learnable positional embeddings."""

    def __init__(self, args):
        super().__init__()
        self.pos_embed = nn.Embedding(num_embeddings=args.max_len + 1, embedding_dim=args.dim)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, seq_h):
        device = seq_h.device
        position_ids = torch.arange(seq_h.size(1), dtype=torch.long, device=device).unsqueeze(0)
        pe = self.pos_embed(position_ids).expand(seq_h.size(0), -1, -1)
        return self.dropout(pe)
