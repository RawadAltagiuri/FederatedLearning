import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_datasets(name, root):
    if name == "mnist":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train = datasets.MNIST(root, train=True, download=True, transform=tf)
        test = datasets.MNIST(root, train=False, download=True, transform=tf)
    elif name == "fmnist":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        train = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
        test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    elif name == "cifar10":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train = datasets.CIFAR10(root, train=True, download=True, transform=tf)
        test = datasets.CIFAR10(root, train=False, download=True, transform=tf)
    else:
        raise ValueError("unknown dataset: " + name)
    return train, test


def stack_dataset(dataset):
    xs = []
    ys = []
    for x, y in dataset:
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.tensor(ys)


def split_iid(dataset, num_clients, seed):
    n = len(dataset)
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(n, generator=generator).tolist()

    shard_size = n // num_clients
    shards = []
    for i in range(num_clients):
        start = i * shard_size
        end = start + shard_size
        shards.append(Subset(dataset, order[start:end]))
    return shards


def make_client_tensors(shards):
    clients = []
    for shard in shards:
        clients.append(stack_dataset(shard))
    return clients


def make_test_loader(dataset, batch_size=512):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
