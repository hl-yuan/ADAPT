import torch
import torch.nn.functional as F
# from kmeans_gpu import kmeans
import math
import numpy as np
import time
import sys
import os
import logging
import pandas as pd
import random
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 42
np.random.seed(seed)
random.seed(seed)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score


def calculate_silhouette_score(data, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(data)
    silhouette_avg = silhouette_score(data, labels)
    return silhouette_avg

def Make_file(config):


    if not os.path.exists("./logs/"):
        os.mkdir("./logs/")
        if not os.path.exists('./logs/' + str(config.datasets[1]) + '/'):
            os.mkdir('./logs/' + str(config.datasets[1]) + '/')
    path = os.path.join("./logs/" + str(config.datasets[1]) + '/')
    if not os.path.exists(path):
        os.makedirs(path)

    log_format = '%(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')

    current_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
    current_time = current_time.replace(":", "_")
    filename = config.datasets[1] + "_time=" + current_time + ".csv"
    results_df = pd.DataFrame(
        columns=["View", "Accuracy", "NMI", "Fscore", "ARI", "Recall", "Precision", "Purity", "Loss"])
    fh = logging.FileHandler(os.path.join(path, filename))
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)

    results_df.to_csv(path + filename, index=False)
    logging.info(config)

    return path, filename


def Entropy_prediction(h_v, d_v, H_b, D_b):
    pro_hv = torch.nn.functional.softmax(h_v, dim=1).to(device)
    pro_hv = torch.clamp(pro_hv, min=1e-10).to(device)
    pro_dv = torch.nn.functional.softmax(d_v, dim=1).to(device)
    pro_dv = torch.clamp(pro_dv, min=1e-10).to(device)
    entropy_hv = (-torch.sum(pro_hv * torch.log(pro_hv), dim=1))# * (1-missing_rate)
    entropy_dv = (-torch.sum(pro_dv * torch.log(pro_dv), dim=1))# * (1-missing_rate)

    pro_hB = torch.nn.functional.softmax(H_b, dim=1).to(device)
    pro_hB = torch.clamp(pro_hB, min=1e-10).to(device)
    pro_dB = torch.nn.functional.softmax(D_b, dim=1).to(device)
    pro_dB = torch.clamp(pro_dB, min=1e-10).to(device)
    entropy_hB = -torch.sum(pro_hB * torch.log(pro_hB), dim=1).to(device)
    entropy_dB = -torch.sum(pro_dB * torch.log(pro_dB), dim=1).to(device)

    Fhb = (entropy_hB / (entropy_hv + entropy_hB))
    Fhv = (entropy_hv / (entropy_hv + entropy_hB))
    Fdb = (entropy_dB / (entropy_dB + entropy_dv))
    Fdv = (entropy_dv / (entropy_dB + entropy_dv))
    return Fhb, Fhv, Fdb, Fdv

def Entropy_predictiond( d_v, D_b):

    pro_dv = torch.nn.functional.softmax(d_v, dim=1).to(device)
    pro_dv = torch.clamp(pro_dv, min=1e-10).to(device)
    entropy_dv = (-torch.sum(pro_dv * torch.log(pro_dv), dim=1))# * (1-missing_rate)

    pro_dB = torch.nn.functional.softmax(D_b, dim=1).to(device)
    pro_dB = torch.clamp(pro_dB, min=1e-10).to(device)
    entropy_dB = -torch.sum(pro_dB * torch.log(pro_dB), dim=1).to(device)

    Fdb = (entropy_dB / (entropy_dB + entropy_dv))
    Fdv = (entropy_dv / (entropy_dB + entropy_dv))
    return Fdb, Fdv

def Prototype_generation(rela_clu, z):
    unique_labels = np.unique(rela_clu)

    # 将标签映射到连续的整数索引（例如 [5,7] → [0,1]）
    label_map = {label: idx for idx, label in enumerate(unique_labels)}
    rela_clu_mapped = np.vectorize(label_map.get)(rela_clu)  # 转换为0-based索引

    num_classes = len(unique_labels)
    rela_clua = torch.from_numpy(rela_clu_mapped).long().to(device)

    # 确保z在GPU上（若使用GPU）
    z = z.to(device)

    one_hot = torch.zeros(rela_clua.size(0), num_classes, device=device)
    one_hot.scatter_(1, rela_clua.unsqueeze(1), 1)
    sum_per_class = torch.mm(one_hot.t(), z)
    count_per_class = one_hot.sum(0)
    prototypes = sum_per_class / count_per_class.unsqueeze(1).clamp(min=1e-6)

    return prototypes




def NormalizeFeaTorch(features):
    rowsum = torch.tensor((features ** 2).sum(1))
    r_inv = torch.pow(rowsum, -0.5)
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag(r_inv)
    normalized_feas = torch.mm(r_mat_inv, features)
    return normalized_feas



def get_Similarity(fea_mat1, fea_mat2):
    Sim_mat = F.cosine_similarity(fea_mat1.unsqueeze(1), fea_mat2.unsqueeze(0), dim=-1)
    return Sim_mat



def euclidean_dist(x, y, root=False):
    """
    Args:
        x: pytorch Variable, with shape [m, d]
        y: pytorch Variable, with shape [n, d]
    Returns:
        dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(1, -2, x, y.t())
    if root:
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist



def next_batch0(X1, X2, batch_size):
    """Return data for next batch"""
    tot = X1.shape[0]

    total = math.ceil(tot / batch_size)  # 如果最后一个batch不满足 batchsize  想要扔掉的话 就直接吧这里的 / 改成 //
    X2 = torch.tensor(X2).t()
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)

        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]

        yield (batch_x1, batch_x2, (i + 1))





def next_batch1(X1, X2, Proto, batch_size):
    """Return data for next batch"""
    tot = X1.shape[0]
    # tot_p = Proto.shape[0]
    total = math.ceil(tot // batch_size)
    X2 = torch.tensor(X2).t()
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)
        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        batch_Dic = Proto[start_idx: end_idx, ...]

        yield (batch_x1, batch_x2, batch_Dic, (i + 1))




def next_batch2(X1, X2, Buffer, missindex, batch_size, Knowledge_size):
    """Return data for next batch"""
    tot = X1.shape[0]
    Proto = Buffer[0]
    diction = Buffer[1]

    tot_p = Proto.shape[0]
    total = math.ceil(tot // batch_size)
    X2 = torch.tensor(X2)
    X2 = X2.t()
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)

        start_idx_p = i * Knowledge_size
        end_idx_p = (i + 1) * Knowledge_size
        end_idx_p = min(tot_p, end_idx_p)

        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        batch_missindex = missindex[start_idx: end_idx, ...]
        batch_Z = diction[start_idx: end_idx, ...]
        batch_Dic = Proto[start_idx_p: end_idx_p, ...]
        # Handle remaining data

        yield (batch_x1, batch_x2, batch_Dic, batch_Z, batch_missindex, (i + 1))

def next_batch3(X1, X2, Buffer, missindex, batch_size, Knowledge_size):
    """Return data for next batch"""
    tot = X1.shape[0]
    Proto = Buffer[0]
    diction = Buffer[1]

    tot_p = Proto.shape[0]
    total = math.ceil(tot / batch_size)
    X2 = torch.tensor(X2)
    X2 = X2.t()
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)

        start_idx_p = i * Knowledge_size
        end_idx_p = (i + 1) * Knowledge_size
        end_idx_p = min(tot_p, end_idx_p)

        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        batch_missindex = missindex[start_idx: end_idx, ...]
        batch_Z = diction[start_idx: end_idx, ...]
        batch_Dic = Proto[start_idx_p: end_idx_p, ...]


        yield (batch_x1, batch_x2, batch_Dic, batch_Z, batch_missindex, (i + 1))



def next_batch4(X1, X2, Buffer, missindex, batch_size, Knowledge_size):
    """Return data for next batch"""
    tot = X1.shape[0]
    Proto = Buffer[0]
    diction = Buffer[1]

    tot_p = Proto.shape[0]
    total = math.ceil(tot / batch_size)
    X2 = torch.tensor(X2)
    X2 = X2.t()
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)

        start_idx_p = i * Knowledge_size
        end_idx_p = (i + 1) * Knowledge_size
        end_idx_p = min(tot_p, end_idx_p)

        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        batch_missindex = missindex[start_idx: end_idx, ...]
        batch_Z = diction[start_idx: end_idx, ...]
        batch_Dic = Proto[start_idx_p: end_idx_p, ...]
        # Handle remaining data

        yield (batch_x1, batch_x2, batch_Dic, batch_Z, batch_missindex, (i + 1))


def cal_std(*arg):
    """Return the average and its std"""
    if len(arg) == 6:
        # logger.info('ACC:' + str(arg[0]))
        # logger.info('NMI:' + str(arg[1]))
        # logger.info('f_mea:' + str(arg[2]))
        # logger.info('ARI:' + str(arg[3]))
        # logger.info('recall:' + str(arg[4]))
        # logger.info('precision:' + str(arg[5]))
        output = """ 
                    ACC {:.2f} std {:.2f} 
                    NMI {:.2f} std {:.2f} 
                    f_mea {:.2f} std {:.2f} 
                    ARI {:.2f} std {:.2f} 
                    recall {:.2f} std {:.2f} 
                    precision {:.2f} std {:.2f}
                    purity {:.2f} std {:.2f}""".format(
                     np.mean(arg[0]), np.std(arg[0]),
                     np.mean(arg[1]), np.std(arg[1]),
                     np.mean(arg[2]), np.std(arg[2]),
                     np.mean(arg[3]), np.std(arg[3]),
                     np.mean(arg[4]), np.std(arg[4]),
                     np.mean(arg[5]), np.std(arg[5]),
                     np.mean(arg[6]), np.std(arg[6]))

    return np.mean(arg[0]), np.std(arg[0]), np.mean(arg[1]), np.std(arg[1]), np.mean(arg[2]), np.std(arg[2]), np.mean(arg[3]), np.std(arg[3]), np.mean(arg[4]), np.std(arg[4]), np.mean(arg[5]), np.std(arg[5]), np.mean(arg[6]), np.std(arg[6])

def get_logger(config):

    if not os.path.exists("./logs/"):
        os.mkdir("./logs/")
        if not os.path.exists('./logs/' + str(config.datasets[1]) + '/'):
            os.mkdir('./logs/' + str(config.datasets[1]) + '/')
    path = os.path.join("./logs/" + str(config.datasets[1]) + '/')
    if not os.path.exists(path):
        os.makedirs(path)

    log_format = '%(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')

    current_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
    current_time = current_time.replace(":", "_")
    filename = config.datasets[1] + "_time=" + current_time + ".csv"
    results_df = pd.DataFrame(columns=["View", "Accuracy", "NMI", "Fscore", "ARI", "Recall", "Precision", "Loss"])
    fh = logging.FileHandler(os.path.join(path, filename))
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)