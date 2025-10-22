import torch.nn as nn
from math import sqrt
import torch.nn.functional as F
from dataLoader import process_batch
from module import GraphEncoder, CascadeEncoder


class MILD(nn.Module):
    def __init__(self, args):
        super(MILD, self).__init__()
        self.dim = args.dim
        self.user_num = args.user_num
        self.preEmbedding = args.preEmbedding

        self.Embed = nn.Embedding(self.user_num, self.dim, padding_idx=0)

        self.GNN = GraphEncoder(args)
        self.SAN = CascadeEncoder(args)

        self.Predict = nn.Linear(self.dim, self.user_num)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, args, data, graph, user_embedding):
        cascade, cas_mask, label, label_mask, bias = process_batch(args, data)

        # Social network graph convolution
        if self.preEmbedding:
            initial_user = self.project(user_embedding)
        else:
            initial_user = self.Embed.weight

        user_Embeddings = self.GNN(initial_user, graph)

        # Extract participants and use Trm for cascade
        casEmbed = F.embedding(cascade, user_Embeddings)
        h = self.SAN(casEmbed, cas_mask, bias)

        # Prediction
        pred_user = self.Predict(h) + label_mask
        pred_user = pred_user.view(-1, pred_user.size(-1))

        return pred_user, label
