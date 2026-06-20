import csv
import os

from fedldp.data import get_datasets, split_iid, make_client_tensors, make_test_loader


def build_loaders(config):
    train, test = get_datasets(config.dataset, config.data_root)
    shards = split_iid(train, config.num_clients, config.seed)
    client_data = make_client_tensors(shards)
    test_loader = make_test_loader(test)
    return client_data, test_loader


def save_rows(path, fieldnames, rows):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def merge_and_save(path, fieldnames, new_rows, replace_methods):
    save_rows(path, fieldnames, load_kept(path, replace_methods) + new_rows)


def load_kept(path, replace_methods):
    kept = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] not in replace_methods:
                    kept.append(row)
    return kept
