import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
from torch import optim
import torch.nn.functional as F
import data_loader
from torch.autograd import Variable
import scipy.io as sio
import copy
import math
import time
import random as rn
from tqdm import tqdm
from Nmetrics import evaluate
import torch
import pandas as pd
import os
# from Knowledge_Generation import Knowledge_Memory
from Loss import *
from network import *
# from Knowledge_Generation import dual_attention
from utils import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

Rec_loss = Loss_Reconstruction().to(device)
Dictionary_rec_loss = Dictionary_recloss().to(device)
distill_loss = DistillLoss().to(device)
guiide_loss = Loss_Konw_Guide().to(device)

def train_view_0(decoder_model,Proto_Gen, KnowDistllNET, optimizer_Streaming, Xv, Y, missindex, v, path, filename, config, cluster, Buffer, loss_para):
    seed = 0
    np.random.seed(seed)
    rn.seed(seed)
    pt_progress = tqdm(range(config.Prpochs), desc=f'Streaming_View{v}_Pretraining')

    for epoch in pt_progress:
        """  Teacher_training  """
        batch_knowledge_base0 = []
        batch_knowledge_base1 = []
        fea_emb = []
        tot_loss = 0
        index_swap = None
        for xs, ys, _, batch_No in next_batch1(Xv, Y, Xv, config.batch_size):
            Proto_Gen = Proto_Gen.cuda()
            xs = np.squeeze(xs, axis=0)
            xs = torch.tensor(xs).to(device)
            decoder_model = decoder_model.to(device)
            KnowDistllNET = KnowDistllNET.to(device)

            xs = xs.squeeze(0)
            z, xr = decoder_model(xs)
            z_a, c_a, attn_a = Proto_Gen(z, index_swap)
            h, d, z_recon = KnowDistllNET(z)

            re_loss1 = Rec_loss(xs, xr)
            re_loss2 = Dictionary_rec_loss(z, z_recon, h)
            loss_guid = guiide_loss(c_a, z)#, z_a
            loss = re_loss1 + re_loss2 + loss_guid

            optimizer_Streaming.zero_grad()
            loss.backward()
            optimizer_Streaming.step()
            tot_loss = float(loss + tot_loss)

            if epoch >= (config.Prpochs - 1):
                fea_emb = fea_emb + z.tolist()
                batch_knowledge_base0 = batch_knowledge_base0 + d.tolist()
                batch_knowledge_base1 = batch_knowledge_base1 + h.tolist()

    with torch.no_grad():
        Xv = torch.tensor(Xv).cuda()
        fea_emb, Xr = decoder_model(Xv)
        Proto_Gen = Proto_Gen.cuda()
        z_fea, c_fea, _ = Proto_Gen(fea_emb, index_swap)
        SI = calculate_silhouette_score(z_fea.detach().cpu().numpy(), config.Cluster)
    z_fea = torch.tensor(z_fea)
    Buffer[0] = torch.tensor(batch_knowledge_base0)
    Buffer[1] = torch.tensor(batch_knowledge_base1)
    Buffer[2] = [torch.zeros_like(x) for x in Buffer[1]]
    Buffer[2][1] = SI
    return z_fea, Buffer


def train_view(decoder_model, Proto_Gen, KnowDistllNET, optimizer_Streaming, Xv, Y, missindex, v, path, filename, config, cluster,  Buffer, loss_para):
    seed = 0
    np.random.seed(seed)
    rn.seed(seed)
    index_swap = None
    if config.missing_rate != 0:
        X_final = []
        for xs, ys, D_b, H_b, miss_no, batch_No in next_batch4(Xv, Y, Buffer, missindex, config.batch_size, config.Knowledge_size):
            cossim_mat = []
            xs = np.squeeze(xs, axis=0)
            xs = torch.tensor(xs).to(device)
            H_b = torch.tensor(H_b).to(device)
            miss_no = torch.tensor(miss_no).to(device)
            if len(H_b) == 0:
                xs = xs
            else:
                D_b = torch.tensor(D_b).to(device)
                Z_b = torch.mm(H_b, D_b).to(device)
                sim_mat = get_Similarity(Z_b, Z_b)
                diag = torch.diag(sim_mat)
                sim_diag = torch.diag_embed(diag)
                sim_mat = sim_mat - sim_diag
                for i in range(len(xs)):
                    if miss_no[i] == 0:
                        sim_mat[:, i] = 0
                    cossim_mat = sim_mat
                for i in range(len(xs)):
                    if miss_no[i] == 0:
                        vec_tmp = cossim_mat[i]
                        _, indices = torch.sort(vec_tmp, descending=True)
                        xs[i] = xs[indices[0]]
            X_final = X_final + xs.tolist()

        X_final = torch.tensor(X_final)
    else:
        X_final = Xv


    with torch.no_grad():
        Xre = torch.tensor(X_final).cuda()
        fea_emb, Xrre = decoder_model(Xre)
        SI = calculate_silhouette_score(fea_emb.detach().cpu().numpy(), config.Cluster)
    alpha = Buffer[2][1] / (SI + Buffer[2][1])
    t_progress = tqdm(range(config.Sepochs), desc=f'Streaming_View{v}_training')

    for epoch in t_progress:

        tot_loss = 0.0
        batch_knowledge_base0 = []
        batch_knowledge_base1 = []

        for xs, ys, D_b, H_b, miss_no, batch_No in next_batch2(X_final, Y, Buffer, missindex, config.batch_size,
                                                               config.Knowledge_size):

            xs = np.squeeze(xs, axis=0)
            xs = torch.tensor(xs).to(device)
            D_b = torch.tensor(D_b).to(device)
            H_b = torch.tensor(H_b).to(device)
            miss_no = torch.tensor(miss_no).to(device)

            decoder_model = decoder_model.to(device)
            KnowDistllNET = KnowDistllNET.to(device)
            xs = xs.squeeze(0)
            z, xr = decoder_model(xs)

            z_a, c_a, attn_a = Proto_Gen(z, index_swap)
            h_v, d_v, z_recon = KnowDistllNET(z)
            re_loss1 = Rec_loss(xs, xr)
            re_loss2 = Dictionary_rec_loss(z, z_recon, h_v)

            loss_guid = guiide_loss(c_a, z)#, z_a
            loss_dis = distill_loss(H_b, D_b, h_v, d_v, alpha)
            loss = (re_loss1 + re_loss2) + loss_para * loss_dis + loss_guid

            optimizer_Streaming.zero_grad()
            loss.backward()
            optimizer_Streaming.step()
            tot_loss = tot_loss + loss

            if epoch >= (config.Sepochs - 1):
                Fhb, Fhv, Fdb, Fdv = Entropy_prediction(h_v, d_v, H_b, D_b)

                batch_knowledge_base0 = batch_knowledge_base0 + (
                            Fdb.unsqueeze(-1) * D_b + Fdv.unsqueeze(-1) * d_v).tolist()
                batch_knowledge_base1 = batch_knowledge_base1 + (
                            Fhb.unsqueeze(-1) * H_b + Fhv.unsqueeze(-1) * h_v).tolist()

    batch_knowledge_base0 = torch.tensor(batch_knowledge_base0)
    batch_knowledge_base1 = torch.tensor(batch_knowledge_base1)
    Buffer[0] = batch_knowledge_base0
    Buffer[1] = batch_knowledge_base1

    with torch.no_grad():
        X_final = torch.tensor(X_final).cuda()
        fea_all, Xr = decoder_model(X_final)
        Proto_Gen = Proto_Gen.cuda()
        z_fea, c_fea, _ = Proto_Gen(fea_all, index_swap)
        SI = calculate_silhouette_score(z_fea.detach().cpu().numpy(), config.Cluster)

        Buffer[2].append(SI)


    z_fea = torch.tensor(z_fea)

    return z_fea, Buffer

