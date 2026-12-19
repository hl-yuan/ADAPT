"""Run one ADAPT experiment using the original training and evaluation code."""

import argparse
from pathlib import Path

import torch

import data_loader
from main import set_seed
from Streaming_model import StreamingVC
from utils import Make_file


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(data_loader.ALL_data))
    parser.add_argument("--missing-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--teacher-epochs", type=int, default=200)
    parser.add_argument("--student-epochs", type=int, default=100)
    parser.add_argument("--dictionary-size", type=int, default=128)
    parser.add_argument("--beta1", type=float, help="Override the dataset's distillation weight")
    args = parser.parse_args()

    if not 0 <= args.missing_rate <= 1:
        parser.error("--missing-rate must be between 0 and 1")
    if min(args.teacher_epochs, args.student_epochs, args.dictionary_size) < 1:
        parser.error("Epoch counts and dictionary size must be positive")
    if not torch.cuda.is_available():
        parser.error("ADAPT requires a CUDA-enabled PyTorch installation and an NVIDIA GPU")

    data_dir = Path(__file__).resolve().parents[1] / "Datasets"
    mat_file = data_dir / (args.dataset + ".mat")
    if not mat_file.is_file():
        parser.error(f"Dataset not found. Place the downloaded file at {mat_file}")
    data_loader.path = str(data_dir)
    data = data_loader.ALL_data[args.dataset]
    config = argparse.Namespace(
        datasets=data, view_num=data["V"], Cluster=data["K"], Protonum=data["protonum"],
        missing_rate=args.missing_rate, seed=args.seed, lr=1e-5, batch_size=256, feature_dim=256,
        Knowledge_size=args.dictionary_size, Prpochs=args.teacher_epochs, Sepochs=args.student_epochs,
        beta1=data["beta1"] if args.beta1 is None else args.beta1,
    )
    set_seed(config.seed)
    path, filename = Make_file(config)
    model = StreamingVC(config, config.missing_rate)
    scores = model.train(path, filename, config.beta1)
    names = ("ACC", "NMI", "F-measure", "ARI", "Recall", "Precision", "Purity")
    print("  ".join(f"{name} {score:.2f}" for name, score in zip(names, scores)))


if __name__ == "__main__":
    run()
