import scipy.io as sio
import torch
import random
import warnings
from torch.utils.data.sampler import SequentialSampler, RandomSampler
import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from numpy.random import randint
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")


# path = './datasets/'

ALL_data = dict(

    YTF10={1: 'YTF10', 'N': 38654, 'K': 10, 'V': 4, 'n_input': [944, 576, 512, 640], "Knowledge_size": 64, "protonum": 10, "beta1": 1e-0},
    YTF20={1: 'YTF20', 'N': 63896, 'K': 20, 'V': 4, 'n_input': [944, 576, 512, 640], "Knowledge_size": 64, "protonum": 20, "beta1": 1e-0},
    NUS={1: 'NUS', 'N': 2400, 'K': 12, 'V': 6, 'n_input': [64, 144, 73, 128, 225, 500], "Knowledge_size": 64, "protonum": 12, "beta1": 1e-1},
    LandUse_21={1: 'LandUse_21', 'N': 2100, 'K': 21, 'V': 3, 'n_input': [20, 59, 40], "Knowledge_size": 32, "protonum": 21, "beta1": 1e-1},
    ALOI_10={1: 'ALOI_10', 'N': 1079, 'K': 10, 'V': 4, 'n_input': [64, 64, 77, 13], "Knowledge_size":64, "protonum": 10, "beta1": 1e-0},
    Aloideep3v={1: 'Aloideep3v', 'N': 10800, 'K': 100, 'V': 3, 'n_input': [2048, 4096, 2048], "Knowledge_size": 64, "protonum": 100,  "beta1": 1e-1},
    oxford4={1: 'oxford4', 'N': 800, 'K': 4, 'V': 3, 'n_input': [1764, 10, 128], "Knowledge_size": 128, "protonum": 4,"beta1": 1e-0},
    ACM={1: 'ACM', 'N': 3025, 'K': 3, 'V': 5, 'n_input': [1870, 3025, 3025, 3025, 3025], "Knowledge_size": (64),
         "protonum": 3, "beta1": 1e2},
)

path = '../Datasets/'


"""other read"""
def load_data2(dataset, missrate):
    dataset_name = dataset[1]
    if dataset_name not in {config[1] for config in ALL_data.values()}:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if dataset_name == 'YTF20':
        X, Y = load_datav2(dataset)
    else:
        X, Y = load_datav1(dataset)

    X, Y, _, _, _, _, _ = Form_Incomplete_Data(missrate=missrate, X=X, Y=Y)
    mask = get_mask_random(len(X), X[0].shape[0], missrate)

    # return X, Y, missindex, X_com, Y_com, index_com, index_incom
    return X, Y, mask





def load_datav2(dataset):
    file_path = os.path.join(path, dataset[1])
    mat_data = sio.loadmat(file_path)
    X_raw = mat_data['X']
    X_raw = X_raw.T
    Y_raw = mat_data['Y']
    Label = np.array(Y_raw).reshape(-1)
    X = []
    mm = MinMaxScaler()
    nn = mat_data['X'].shape[0]
    print(nn)
    for i in range(dataset['V']):
        view_data = np.array(X_raw[0, i], dtype=np.float32)

        view_data = mm.fit_transform(view_data)  # 归一化
        X.append(view_data)
    Y = [Label for _ in range(len(X))]
    return X, Y

def load_datav1(dataset):
    file_path = os.path.join(path, dataset[1])
    mat_data = sio.loadmat(file_path)
    X_raw = mat_data['X']
    Y_raw = mat_data['Y']
    Label = np.array(Y_raw).reshape(-1)

    X = []
    mm = MinMaxScaler()

    for i in range(dataset['V']):
        from scipy.sparse import csc_matrix
        if isinstance(X_raw[0, i], csc_matrix):
            view_data = np.array(X_raw[0, i].toarray(), dtype=np.float32)
        else:
            view_data = np.array(X_raw[0, i], dtype=np.float32)

        view_data = mm.fit_transform(view_data)
        X.append(view_data)
    Y = [Label for _ in range(len(X))]
    return X, Y

class TrainDataset_Com(torch.utils.data.Dataset):
    def __init__(self, X_list, Y_list):
        self.X_list = X_list
        self.Y_list = Y_list

    def __getitem__(self, index):
        current_x_list = []
        current_y_list = []
        current_x = self.X_list[index]
        current_x_list.append(current_x)
        current_y = self.Y_list
        current_y_list.append(current_y)

        return current_x_list, current_y_list

    def __len__(self):
        return self.X_list.shape[0]

class Data_Sampler(object):

    def __init__(self, pairs, shuffle=False, batch_size=1, drop_last=False):
        if shuffle:
            self.sampler = RandomSampler(pairs)
        else:
            self.sampler = SequentialSampler(pairs)
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                batch = [batch]
                yield batch
                batch = []
        if len(batch) > 0 and not self.drop_last:
            batch = [batch]
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        else:
            return (len(self.sampler) + self.batch_size - 1) // self.batch_size






def get_mask_random(view_num, alldata_len, missing_rate):
    """Randomly generate incomplete data information, simulate partial view data with complete view data
    :param view_num:view number
    :param alldata_len:number of samples
    :param missing_rate:Defined in section 4.1 of the paper
    :return: mask
    """
    full_matrix = np.ones((int(alldata_len * (1 - missing_rate)), view_num))

    alldata_len = alldata_len - int(alldata_len * (1 - missing_rate))
    missing_rate = 0.5
    if alldata_len != 0:
        one_rate = 1.0 - missing_rate
        if one_rate <= (1 / view_num):
            enc = OneHotEncoder()  # n_values=view_num
            view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray()
            full_matrix = np.concatenate([view_preserve, full_matrix], axis=0)
            choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
            matrix = full_matrix[choice]
            return matrix
        error = 1
        if one_rate == 1:
            matrix = randint(1, 2, size=(alldata_len, view_num))
            full_matrix = np.concatenate([matrix, full_matrix], axis=0)
            choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
            matrix = full_matrix[choice]
            return matrix
        while error >= 0.005:
            enc = OneHotEncoder()  # n_values=view_num
            view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray()
            one_num = view_num * alldata_len * one_rate - alldata_len
            ratio = one_num / (view_num * alldata_len)
            matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100))
            a = np.sum(((matrix_iter + view_preserve) > 1))
            one_num_iter = one_num / (1 - a / one_num)
            ratio = one_num_iter / (view_num * alldata_len)
            matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100))
            matrix = ((matrix_iter + view_preserve) > 0)
            ratio = np.sum(matrix) / (view_num * alldata_len)
            error = abs(one_rate - ratio)
        full_matrix = np.concatenate([matrix, full_matrix], axis=0)

    choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
    matrix = full_matrix[choice]
    return matrix








#
def get_mask(view_num, alldata_len, missing_rate):
    '''生成缺失矩阵：
    view_num为视图数
    alldata_len为数据长度
    missing_rate为缺失率
    return 缺失矩阵 alldata_len*view_num大小的0和1矩阵
    '''
    missindex = np.ones((alldata_len, view_num))
    b=((10 - 10*missing_rate)/10) * alldata_len
    miss_begin = int(b)  # 缺失开始的索引
    for i in range(miss_begin, alldata_len):
        missdata = np.random.randint(0, high=view_num,
                                     size=view_num - 1)
        missindex[i, missdata] = 0

    return missindex
#
#
#
#
def Form_Incomplete_Data(missrate=0.5, X=[], Y=[]):
    np.random.seed(1)


    size = len(Y[0])  # 样本数
    index = [i for i in range(size)]
    view_num = len(X)  # 视图数
    if len(Y) == 1:
        for _ in range(view_num):
            Y.append(Y[0])

    np.random.shuffle(index)  # 随机打乱索引


    for v in range(view_num):
        X[v] = X[v][index]
        Y[v] = Y[v][index]


    # 生成缺失矩阵，保证第一个视图完整
    missindex = get_mask(view_num - 1, size, missrate)  # 生成剩余视图的缺失矩阵

    # 在前面插入一个全1列，保证第一个视图完整
    missindex = np.hstack((np.ones((size, 1)), missindex))

    index_complete = [[] for _ in range(view_num)]
    index_partial = [[] for _ in range(view_num)]

    for i in range(size):
        for j in range(view_num):
            if missindex[i, j] == 1:
                index_complete[j].append(i)
            else:
                index_partial[j].append(i)

    # 使所有视图的完整样本数相等
    filled_index_com = [[] for _ in range(view_num)]
    max_len = max(len(index_complete[v]) for v in range(1, view_num))  # 仅考虑第 2~n 视图

    for v in range(1, view_num):  # 跳过第一个视图
        if len(index_complete[v]) < max_len:
            diff_len = max_len - len(index_complete[v])
            diff_value = random.sample(index_complete[v], diff_len)
            filled_index_com[v] = index_complete[v] + diff_value
        else:
            filled_index_com[v] = index_complete[v]

    # 第一个视图本来就是完整的，直接赋值
    filled_index_com[0] = index_complete[0]

    filled_X_complete = [X[i][filled_index_com[i]] for i in range(view_num)]
    filled_Y_complete = [Y[i][filled_index_com[i]] for i in range(view_num)]

    for v in range(view_num):
        X[v] = torch.from_numpy(X[v])
        filled_X_complete[v] = torch.from_numpy(filled_X_complete[v])

    return X, Y, missindex, filled_X_complete, filled_Y_complete, index_complete, index_partial

