import numpy as np
import torch.optim
from sklearn.cluster import KMeans
import data_loader
import matplotlib
import time
import itertools
from Nmetrics import evaluate
from network import *
import pandas as pd
from Streaming_train import train_view_0, train_view
import logging
from Knowledge_Generation import *
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

from prototype_gen import dual_attention
class StreamingVC():
    def __init__(self, config, missingrate):

        self.feature_dim = config.feature_dim
        print(config.datasets)
        self.missingrate = missingrate
        self.X, self.Y, self.missindex = data_loader.load_data2(config.datasets, self.missingrate)

        self.datasets = config.datasets
        self.cluster, self.v = config.Cluster, config.view_num
        self.n_view = config.view_num
        self.Knowledge_size = config.Knowledge_size

        self.input_dim = [self.X[v].shape[1] for v in range(self.n_view)]
        self.lr = config.lr
        self.beta1 = config.beta1

        self.batch_size = config.batch_size
        self.Protonum = config.Protonum
        self.config = config



    def train(self, path, filename, loss_para):

        print("****************  begin training ****************")


        start = time.time()
        Buffer = []
        for _ in range(3):
            Buffer.append(None)
        Stre_fea = []


        for v in range(self.n_view):

            self.input_X_dim = self.input_dim[v]
            print("**************** dataset:{}, view:{}, input_dim:{}, Cluster_number:{}  ****************".format(self.datasets[1], v, self.input_X_dim,self.cluster))




            decoder_model = Autoencoder(self.input_X_dim, self.feature_dim, self.cluster, activation='relu', batchnorm=True)

            Proto_Gen = dual_attention(dim=self.feature_dim, num=self.Protonum)
            KnowDistllNET = RASAE(self.feature_dim,self.Knowledge_size ,self.batch_size)

            optimizer_Streaming = torch.optim.Adam(itertools.chain(decoder_model.parameters(), KnowDistllNET.parameters(), Proto_Gen.parameters()), lr=self.lr)

            decoder_model = decoder_model.to(device)
            KnowDistllNET = KnowDistllNET.to(device)
            Proto_Gen = Proto_Gen.cuda()


            if v == 0:
                fea_end, Buffer_0 = train_view_0(decoder_model,Proto_Gen,KnowDistllNET, optimizer_Streaming, self.X[v], self.Y, self.missindex[:,v], v, path, filename, self.config, self.cluster, Buffer, loss_para)
                Buffer = Buffer_0

            else:
                fea_end, Buffer_v = train_view(decoder_model, Proto_Gen, KnowDistllNET, optimizer_Streaming, self.X[v], self.Y, self.missindex[:,v], v, path, filename, self.config, self.cluster, Buffer, loss_para)
                Buffer = Buffer_v

            Stre_fea.append(fea_end.detach().cpu().numpy())




            for j in range(v):
                Stre_fea[j] = Stre_fea[j]
            Labels = self.Y[0]
            estimator = KMeans(n_clusters=self.cluster)

            Stre_cluster = Stre_fea[0]
            for i in range(1, len(Stre_fea)):
                Stre_cluster = np.concatenate((Stre_cluster, Stre_fea[i]), axis=1)

            estimator.fit(Stre_cluster)
            pred_final = estimator.labels_

            acc, nmi, purity, fscore, precision, recall, ari = evaluate(Labels, pred_final)
            acc, nmi, fscore, ari, recall, precision, purity = map(lambda x: round(x * 100, 2),
                                                                   [acc, nmi, fscore, ari, recall, precision, purity])


        end = time.time ()
        runing_time = end - start
        logging.info("--------over training:{}--------".format(runing_time))

        return acc, nmi, fscore, ari, recall, precision, purity



