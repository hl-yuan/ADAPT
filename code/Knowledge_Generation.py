import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.functional import normalize
from sklearn.cluster import KMeans
import random as rn
import numpy as np
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")





class RASAE(nn.Module):
    def __init__(self, fea_dim, fea_dic, num_sample):
        super().__init__()
        self.fea_dim = fea_dim
        self.fea_dic = fea_dic
        self.num_sample = num_sample
        self.delta = 1.0
        self.W = nn.Parameter(torch.eye(self.fea_dic, self.num_sample, device=device))
        # 编码器参数
        self.encoder = nn.Linear(fea_dim, fea_dic)  # W_enc: [d, k], b: [k]
        self.multiplier = nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)
        # 解码器参数

        self.Relax = nn.Parameter(torch.zeros(fea_dic, self.fea_dim, device=device))
    def get_dictionary(self, A):
        """
        Get the dictionary.

        Returns
        -------
        torch.Tensor
            The dictionary tensor of shape (K, dimensions).
        """
        # num_sample = len(A)
        # self.W = nn.Parameter(torch.eye(self.fea_dic, num_sample, device=device))
        with torch.no_grad():
            # ensure W remains row-stochastic (positive and row sum to one)
            W = torch.relu(self.W)
            W /= (W.sum(dim=-1, keepdim=True) + 1e-8)
            self.W.data = W

            # enforce the norm constraint on Lambda to limit deviation from conv(A)
            norm_Lambda = self.Relax.norm(dim=-1, keepdim=True)  # norm per row
            scaling_factor = torch.clamp(self.delta / norm_Lambda, max=1)  # safe scaling factor
            self.Relax.data *= scaling_factor  # scale Lambda to satisfy ||Lambda|| < delta

        # compute the dictionary as a convex combination plus relaxation
        D = self.W @ A + self.Relax
        # print("Relax= ",self.Relax)
        #
        # print("multiplier= ", torch.exp(self.multiplier))
        return D * torch.exp(self.multiplier)




    def forward(self, Z):

        # 编码器
        H0 = self.encoder(Z)
        H = torch.sigmoid(H0)  # [n, k]

        # 稀疏性增强 (Top-K选择)
        k_sparse = self.fea_dic  # 保留前10个最大激活
        topk_mask = torch.zeros_like(H)
        values, indices = torch.topk(H, k_sparse, dim=1)
        topk_mask.scatter_(1, indices, values)
        H = topk_mask

        # 字典学习
        D = self.get_dictionary(Z)
        Z_recon = torch.mm(H , D)  # [n, d]
        return H, D, Z_recon