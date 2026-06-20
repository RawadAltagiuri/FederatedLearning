import argparse

from fedldp.config import Config
from fedldp.federated import run
from experiments.common import build_loaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument("--method", default="fedavg")
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--clients", type=int, default=100)
    parser.add_argument("--clients-per-round", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=10.0)
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()

    config = Config(
        dataset=args.dataset,
        method=args.method,
        rounds=args.rounds,
        num_clients=args.clients,
        clients_per_round=args.clients_per_round,
        dp_epsilon=args.epsilon,
        eval_every=args.eval_every,
    )
    client_data, test_loader = build_loaders(config)
    history, info = run(config, client_data, test_loader)
    print("final accuracy:", round(history[-1][1], 4))
    print("mean noise std:", round(info["mean_noise_std"], 5))


if __name__ == "__main__":
    main()
