import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Config:
    dataset: str = "mnist"
    method: str = "fedavg"
    num_clients: int = 100
    clients_per_round: int = 10
    rounds: int = 150
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.01
    lr_decay: float = 0.995
    momentum: float = 0.5
    dp_epsilon: float = 10.0
    dp_delta: float = 1e-5
    dp_clip: float = 35.0
    alpha: float = 0.02

    eval_every: int = 1
    seed: int = 1
    device: str = "cuda"
    data_root: str = "./data"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
