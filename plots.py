import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = "results"


def plot_tradeoff(csv_name="tradeoff.csv", prefix="tradeoff_"):
    path = os.path.join(RESULTS_DIR, csv_name)
    if not os.path.exists(path):
        return
    data = pd.read_csv(path)

    for dataset in data["dataset"].unique():
        subset = data[data["dataset"] == dataset]
        plt.figure()

        for method in ["ldpfl", "adapldpfl"]:
            points = subset[subset["method"] == method].sort_values("epsilon")
            plt.plot(points["epsilon"], points["accuracy"], marker="o", label=method)

        reference = subset[subset["method"] == "fedavg"]
        if not reference.empty:
            plt.axhline(reference["accuracy"].iloc[0], linestyle="--",
                        color="gray", label="fedavg (no DP)")

        plt.xlabel("privacy budget (epsilon) - lower means more privacy")
        plt.ylabel("test accuracy")
        plt.title("Privacy vs accuracy - " + dataset)
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, prefix + dataset + ".png"))
        plt.close()


def plot_convergence(csv_name="convergence.csv", prefix="convergence_"):
    path = os.path.join(RESULTS_DIR, csv_name)
    if not os.path.exists(path):
        return
    data = pd.read_csv(path)

    for dataset in data["dataset"].unique():
        subset = data[data["dataset"] == dataset]
        plt.figure()

        for method in ["fedavg", "ldpfl", "adapldpfl"]:
            points = subset[subset["method"] == method].sort_values("round")
            plt.plot(points["round"], points["accuracy"], label=method)

        plt.xlabel("communication round")
        plt.ylabel("test accuracy")
        plt.title("Convergence - " + dataset)
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, prefix + dataset + ".png"))
        plt.close()


def main():
    plot_tradeoff("tradeoff.csv", "tradeoff_")
    plot_convergence("convergence.csv", "convergence_")
    plot_tradeoff("tradeoff_cifar300.csv", "tradeoff300_")
    plot_convergence("convergence_cifar300.csv", "convergence300_")
    print("plots written to", RESULTS_DIR)


if __name__ == "__main__":
    main()
