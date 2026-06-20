import argparse

from fedldp.config import Config
from fedldp.federated import run
from experiments.common import build_loaders, save_rows, load_kept


EPSILONS = [1, 2, 4, 7, 10]
FIELDS = ["dataset", "method", "epsilon", "noise_std", "accuracy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="mnist,fmnist,cifar10")
    parser.add_argument("--methods", default="fedavg,ldpfl,adapldpfl")
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--clients-per-round", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--out", default="results/tradeoff.csv")
    args = parser.parse_args()

    datasets = args.datasets.split(",")
    methods = args.methods.split(",")

    rows = load_kept(args.out, set())          # keep everything already done
    done = {(r["dataset"], r["method"], str(r["epsilon"])) for r in rows}

    for dataset in datasets:
        base = Config(dataset=dataset, rounds=args.rounds,
                      clients_per_round=args.clients_per_round,
                      eval_every=args.eval_every)
        client_data, test_loader = build_loaders(base)
        for method in methods:
            if method == "fedavg":
                if (dataset, "fedavg", "") in done:
                    continue
                config = Config(dataset=dataset, method="fedavg", rounds=args.rounds,
                                clients_per_round=args.clients_per_round,
                                eval_every=args.eval_every)
                history, info = run(config, client_data, test_loader)
                rows.append({
                    "dataset": dataset, "method": "fedavg", "epsilon": "",
                    "noise_std": "", "accuracy": history[-1][1],
                })
                save_rows(args.out, FIELDS, rows)
                continue

            for epsilon in EPSILONS:
                if (dataset, method, str(epsilon)) in done:
                    continue
                config = Config(dataset=dataset, method=method, rounds=args.rounds,
                                clients_per_round=args.clients_per_round,
                                eval_every=args.eval_every, dp_epsilon=epsilon)
                history, info = run(config, client_data, test_loader)
                rows.append({
                    "dataset": dataset, "method": method, "epsilon": epsilon,
                    "noise_std": round(info["mean_noise_std"], 5),
                    "accuracy": history[-1][1],
                })
                save_rows(args.out, FIELDS, rows)

    print("saved", args.out)


if __name__ == "__main__":
    main()
