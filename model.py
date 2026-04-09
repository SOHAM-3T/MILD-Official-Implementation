from math import sqrt

import torch.nn as nn
import torch.nn.functional as F

from dataLoader import process_batch
from module import CascadeEncoder, GraphEncoder


class MILD(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.user_num = args.user_num
        self.preEmbedding = args.preEmbedding

        self.embed = nn.Embedding(self.user_num, self.dim, padding_idx=0)
        self.embedding_projection = nn.Linear(self.dim, self.dim) if self.preEmbedding else None

        self.gnn = GraphEncoder(args)
        self.san = CascadeEncoder(args)
        self.predict = nn.Linear(self.dim, self.user_num)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / sqrt(self.dim)
        for weight in self.parameters():
            if weight.requires_grad:
                weight.data.uniform_(-stdv, stdv)

    def forward(self, args, data, graph, user_embedding=None, return_attention=False):
        cascade, cas_mask, label, label_mask, bias = process_batch(args, data)

        if self.preEmbedding:
            if user_embedding is None:
                raise ValueError("preEmbedding=True requires user_embedding to be provided")
            initial_user = self.embedding_projection(user_embedding)
        else:
            initial_user = self.embed.weight

        user_embeddings = self.gnn(initial_user, graph)
        cascade_embed = F.embedding(cascade, user_embeddings)

        if return_attention:
            hidden, attn_weights = self.san(cascade_embed, cas_mask, bias, return_attention=True)
        else:
            hidden = self.san(cascade_embed, cas_mask, bias)
            attn_weights = None

        pred_user = self.predict(hidden) + label_mask
        pred_user = pred_user.view(-1, pred_user.size(-1))

        if return_attention:
            return pred_user, label, attn_weights
        return pred_user, label
