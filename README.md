# Federated Learning with Local Differential Privacy

A small PyTorch simulator for studying the privacy/accuracy trade-off in Federated
Learning. It implements three methods and compares them across MNIST, Fashion-MNIST,
and CIFAR-10:

- `fedavg` - plain Federated Averaging, no privacy (accuracy reference).
- `ldpfl` - local differential privacy: clip gradients, add fixed Gaussian noise
  calibrated to the privacy budget.
- `adapldpfl` - the AdapLDP-FL method: a per-client adaptive noise scaler plus a
  direction-correction step instead of clipping.

The privacy budget is `epsilon` (lower means stronger privacy and more noise).

## Setup

```
python -m venv .venv
.\.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

A GPU is used automatically if available, otherwise the code runs on CPU. The first
run downloads the datasets into `./data`.

## Running

Single run (quick check):

```
python -m experiments.run_single --dataset mnist --method adapldpfl --rounds 150 --epsilon 10
```

Privacy/accuracy sweep over epsilon (writes `results/tradeoff.csv`):

```
python -m experiments.run_tradeoff --datasets mnist,fmnist,cifar10
```

Convergence curves at a fixed budget (writes `results/convergence.csv`):

```
python -m experiments.run_convergence --datasets mnist,fmnist,cifar10 --epsilon 2
```

Build the figures from the CSVs:

```
python plots.py
```

Common flags: `--datasets`, `--methods`, `--rounds`, `--clients-per-round`,
`--eval-every`, `--out`. The trade-off script sweeps epsilon over {1, 2, 4, 7, 10}.

## Reproducing the reported results

Run these in order. Each writes a CSV into `results/`, and the last builds the
figures. A fixed seed is used, so results are stable across repeats on the same
machine; small differences are possible on other hardware. The full set takes a
couple of hours on a single GPU.

```
# main study: trade-off and convergence at 150 rounds, all three datasets
python -m experiments.run_tradeoff --datasets mnist,fmnist,cifar10
python -m experiments.run_convergence --datasets mnist,fmnist,cifar10 --epsilon 2

# CIFAR-10 extended study at 300 rounds
python -m experiments.run_tradeoff --datasets cifar10 --rounds 300 --out results/tradeoff_cifar300.csv
python -m experiments.run_convergence --datasets cifar10 --rounds 300 --epsilon 2 --out results/convergence_cifar300.csv

# figures
python plots.py
```

The scripts resume: re-running a command skips runs already present in its output
CSV, so an interrupted study can be continued by running the same command again.

## Implementation

`fedldp/` is the simulator:

- `config.py` - run settings (dataset, method, rounds, epsilon, etc.).
- `data.py` - dataset loading and the IID split into 100 client shards.
- `models.py` - the convolutional network.
- `dp.py` - weight flattening, sensitivity, and the Gaussian noise scale.
- `client.py` - local training, the adaptive noise scaler, and the direction matrix.
- `server.py` - FedAvg aggregation and test-set evaluation.
- `federated.py` - the communication-round loop that ties the three methods together.

`experiments/` holds the scripts that run sweeps and save CSVs to `results/`.
`plots.py` turns those CSVs into figures.

Each round samples 10 of 100 clients. A client trains locally, then either uploads
its update directly (`fedavg`), adds fixed calibrated noise (`ldpfl`), or applies the
adaptive scaler and direction matrix (`adapldpfl`) before uploading. The server
averages the uploads. Noise is calibrated through the Gaussian mechanism, with the
total budget split across the rounds.
