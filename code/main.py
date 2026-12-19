import argparse
import data_loader
from Streaming_model import StreamingVC
import random as rn
from torch.backends import cudnn
import collections
from utils import *

use_cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if use_cuda else 'cpu')

def set_seed(seed):
    np.random.seed(seed)
    rn.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.enabled = False

# 主函数
def main(config):

    seed = [1, 2, 3, 4, 5]
    path, filename = Make_file(config)
    loss_para = config.beta1

    for missingrate in [0.0, 0.1,0.2,0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        logging.info("--------Missing Rate:{}--------".format(missingrate))
        config.missing_rate = missingrate
        accumulated_metrics = collections.defaultdict(list)

        for i in range(len(seed)):
            torch.cuda.empty_cache()

            logging.info("--------seed:{}--------".format(seed[i]))
            np.random.seed(seed[i])
            rn.seed(seed[i])
            os.environ['PYTHONHASHSEED'] = str(seed[i])
            torch.cuda.empty_cache()
            torch.manual_seed(seed[i])
            torch.cuda.manual_seed(seed[i])
            torch.cuda.manual_seed_all(seed[i])
            cudnn.enabled = False

            print("Information", config)
            print('seed: ' + str(seed[i]))

            DSVC = StreamingVC(config, missingrate)
            acc, nmi, fscore, ari, recall, precision, purity = DSVC.train(path, filename, loss_para)

            accumulated_metrics['acc'].append(acc)
            accumulated_metrics['nmi'].append(nmi)
            accumulated_metrics['f_mea'].append(fscore)
            accumulated_metrics['ari'].append(ari)
            accumulated_metrics['recall'].append(recall)
            accumulated_metrics['precision'].append(precision)
            accumulated_metrics['purity'].append(purity)

        metrics_summary = cal_std(
            accumulated_metrics['acc'], accumulated_metrics['nmi'], accumulated_metrics['f_mea'],
            accumulated_metrics['ari'], accumulated_metrics['recall'],
            accumulated_metrics['precision'], accumulated_metrics['purity']
        )

        result_row = [f"{mean:.2f} / {std:.2f}" for mean, std in zip(metrics_summary[::2], metrics_summary[1::2])]
        result_row = [f"MissingRate={missingrate}"] + result_row
        print(result_row)



i_d = {
    0: "YTF10",
    1: "YTF20",
    2: "NUS",
    3: "LandUse_21",
    4: "ALOI_10",
    5: "Aloideep3v",
    6: "oxford4",
    7: "ACM",
}

if __name__ == '__main__':

    selected_datasets = list(i_d.keys())

    for dataset_id in selected_datasets:
        dataset_name = i_d[dataset_id]
        print(f"Processing dataset: {dataset_name}")

        # 数据加载
        my_data_dic = data_loader.ALL_data
        data_para = my_data_dic[dataset_name]

        parser = argparse.ArgumentParser()
        parser.add_argument('--i_d', type=int, default=dataset_id)
        parser.add_argument('--datasets', default=data_para)
        parser.add_argument('--mode', type=str, default='train')
        parser.add_argument('--lr', type=list, default=1e-5)
        parser.add_argument('--beta1', type=float, default=data_para['beta1'])
        # parser.add_argument('--beta2', type=float, default=data_para['beta2'])
        parser.add_argument('--batch_size', type=int, default=256)
        parser.add_argument('--feature_dim', type=int, default=256)
        parser.add_argument('--Knowledge_size', type=int, default=128)  #data_para['Knowledge_size']
        parser.add_argument('--missing_rate', type=int, default=0.0)
        parser.add_argument('--view_num', type=int, default=data_para['V'])
        parser.add_argument('--Cluster', type=int, default=data_para['K'])
        parser.add_argument('--Protonum', type=int, default=data_para['protonum'])
        parser.add_argument('--Tepochs', type=int, default=400)
        parser.add_argument('--Prpochs', type=int, default=200)
        parser.add_argument('--Sepochs', type=int, default=100)
        config = parser.parse_args()
        # 运行主程序
        main(config)
