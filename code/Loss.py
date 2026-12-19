import math

import torch
import torch.nn.functional as F
from utils import *
import torch.nn as nn

import numpy as np
from scipy.stats import wasserstein_distance

class Loss_Reconstruction(nn.Module):

    def __init__(self):
        super(Loss_Reconstruction, self).__init__()

    def forward(self, xs, xr):
        RF = torch.nn.MSELoss(reduction='mean').cuda()
        loss = RF(xs, xr)
        return loss

class Dictionary_recloss(nn.Module):
    def __int__(self):
        super(Dictionary_recloss).__int__()

    def forward(self, Z, Zrec, HV):

        RF = torch.nn.MSELoss(reduction='mean').cuda()
        loss = RF(Z, Zrec) + HV.norm(p=1)


        return 0.001 * loss #0.001


class Loss_Konw_Guide(nn.Module):

    def __init__(self):
        super(Loss_Konw_Guide, self).__init__()

    def forward(self, proto, feature):#,z_recon
        feature = F.normalize(feature, dim=1)
        # z_recon = F.normalize(z_recon, dim=1)
        proto = F.normalize(proto, dim=1)

        feature[torch.isinf(feature)] = 0
        feature[torch.isnan(feature)] = 0
        # z_recon[torch.isinf(z_recon)] = 0
        # z_recon[torch.isnan(z_recon)] = 0
        proto[torch.isinf(proto)] = 0
        proto[torch.isnan(proto)] = 0

        tau = 1
        sim_matrix_F = torch.matmul(proto, feature.T) / tau
        # sim_matrix_Z = torch.matmul(proto, z_recon.T) / tau
        # sim_matrix_Z_softmax = F.softmax(sim_matrix_Z,dim=1)
        log_softmax_sim_matrix = F.log_softmax(sim_matrix_F, dim=1)
        # lossg =sim_matrix_Z_softmax * log_softmax_sim_matrix
        loss = -(log_softmax_sim_matrix).mean()

        return loss

class DistillLoss(nn.Module):
    def __init__(self):
        super(DistillLoss, self).__init__()

    def forward(self, H_b, D_b, H_v, D_v, alpha):
         Z_b = torch.mm(H_b, D_b).to(device)
         Z_b2v = torch.mm(H_b, D_v).to(device)
         Z_v2b = torch.mm(H_v, D_b).to(device)
         Z_v = torch.mm(H_v, D_v).to(device)

         Z_F = (Z_b2v + Z_v2b) / 2

         Z_b, Z_b2v, Z_v, Z_F = nn.functional.normalize(Z_b, dim=1), nn.functional.normalize(Z_b2v, dim=1), nn.functional.normalize(Z_v, dim=1), nn.functional.normalize(Z_F, dim=1)

         sim_b2F = get_Similarity(Z_b, Z_F).to(device)
         sim_v2F = get_Similarity(Z_v, Z_F).to(device)
         sim_vb = get_Similarity(Z_v, Z_b).to(device)

         pos1 = (sim_b2F.exp()).diag()
         pos2 = (sim_v2F.exp()).diag()

         Q1 = pos1 / ((sim_b2F.exp() + sim_vb.exp()).fill_diagonal_(0).sum(dim=1))
         Q2 = pos2 / (sim_v2F.exp() + sim_vb.exp()).fill_diagonal_(0).sum(dim=1)
         # Q1 = pos1 / ((sim_b2F.exp()).sum(dim=1))
         # Q2 = pos2 / (sim_v2F.exp()).sum(dim=1)
         Q1 = torch.nn.functional.softmax(Q1).to(device)
         Q2 = torch.nn.functional.softmax(Q2).to(device)
         S = torch.sum(torch.pow(Q1, alpha) * torch.pow(Q2, 1 - alpha))
         loss = torch.log(S)/(alpha*(alpha-1))

         return loss
