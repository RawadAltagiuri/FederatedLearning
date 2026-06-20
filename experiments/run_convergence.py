import argparse

from fedldp.config import Config
from fedldp.federated import run
from experiments.common import build_loaders, save_rows, load_kept


FIELDS = ["dataset", "method", "round", "accuracy"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="mnist,fmnist,cifar10")
    parser.add_argument("--methods", default="fedavg,ldpfl,adapldpfl")
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--clients-per-round", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=10.0)
    parser.add_argument("--out", default="results/convergence.csv")
    args = parser.parse_args()

    datasets = args.datasets.split(",")
    methods = args.methods.split(",")

    rows = load_kept(args.out, set())          # cache the done runs to avoid re-running them
    done = {(r["dataset"], r["method"]) for r in rows}

    for dataset in datasets:
        base = Config(dataset=dataset, rounds=args.rounds,
                      clients_per_round=args.clients_per_round,
                      eval_every=args.eval_every)
        client_data, test_loader = build_loaders(base)

        for method in methods:
            if (dataset, method) in done:
                continue
            config = Config(dataset=dataset, method=method, rounds=args.rounds,
                            clients_per_round=args.clients_per_round,
                            eval_every=args.eval_every, dp_epsilon=args.epsilon)
            history, info = run(config, client_data, test_loader)
            for rnd, accuracy in history:
                rows.append({
                    "dataset": dataset, "method": method,
                    "round": rnd, "accuracy": accuracy,
                })
            save_rows(args.out, FIELDS, rows)

    print("saved", args.out)


if __name__ == "__main__":
    main()
