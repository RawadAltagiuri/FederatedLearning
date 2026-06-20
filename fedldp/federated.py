import random

import torch
from tqdm import tqdm

from fedldp.config import set_seed, pick_device
from fedldp.models import build_model
from fedldp.dp import (get_flat_params, set_flat_params, gaussian_noise,
                       gaussian_scale, cal_sensitivity)
from fedldp.client import local_train, noise_scaler, apply_direction
from fedldp.server import evaluate, average_vectors


def run(config, client_data, test_loader, verbose=True):
    set_seed(config.seed)
    device = pick_device(config.device)

    model = build_model(config.dataset).to(device)
    global_vec = get_flat_params(model)
    prev_global = global_vec.clone()

    client_c = [0.001] * config.num_clients
    c_g = 0.001
    local_prev = [global_vec.clone() for _ in range(config.num_clients)]

    frac = config.clients_per_round / config.num_clients
    eps_round = config.dp_epsilon / (frac * config.rounds)

    noise_sum = 0.0
    noise_count = 0

    history = []
    rounds = range(config.rounds)
    if verbose:
        rounds = tqdm(rounds, desc=config.method)

    for rnd in rounds:
        lr_t = config.lr * (config.lr_decay ** rnd)
        selected = random.sample(range(config.num_clients), config.clients_per_round)
        uploads = []
        round_c = []

        for cid in selected:
            set_flat_params(model, global_vec)
            x_all = client_data[cid][0]
            clip = None if config.method == "fedavg" else config.dp_clip
            local_vec = local_train(model, client_data[cid], lr_t, config.local_epochs,
                                     config.batch_size, device, config.momentum, clip)

            if config.method == "fedavg":
                uploads.append(local_vec)
                continue

            sensitivity = cal_sensitivity(lr_t, config.dp_clip, x_all.size(0))

            if config.method == "ldpfl":
                scale = gaussian_scale(1.0, eps_round, config.dp_delta, sensitivity)
                uploads.append(local_vec + gaussian_noise(local_vec.shape, scale, device))

            elif config.method == "adapldpfl":
                if rnd > 0:
                    client_c[cid] = noise_scaler(client_c[cid], c_g, global_vec,
                                                 local_vec, config.local_epochs, lr_t)
                    client_c[cid] = max(client_c[cid], 0.01)
                scale = gaussian_scale(client_c[cid], eps_round, config.dp_delta, sensitivity)
                noised = local_vec + gaussian_noise(local_vec.shape, scale, device)
                if rnd > 0:
                    upload = apply_direction(noised, local_prev[cid], global_vec,
                                             prev_global, config.alpha)
                else:
                    upload = noised
                local_prev[cid] = noised
                uploads.append(upload)
                round_c.append(client_c[cid])
            else:
                raise ValueError("unknown method: " + config.method)

            noise_sum += scale
            noise_count += 1

        prev_global = global_vec.clone()
        global_vec = average_vectors(uploads)
        if round_c:
            c_g = sum(round_c) / len(round_c)

        last_round = rnd == config.rounds - 1
        if (rnd + 1) % config.eval_every == 0 or last_round:
            set_flat_params(model, global_vec)
            accuracy = evaluate(model, test_loader, device)
            history.append((rnd + 1, accuracy))
            if verbose:
                rounds.set_postfix(acc=round(accuracy, 4))

    mean_noise = noise_sum / noise_count if noise_count else 0.0
    return history, {"mean_noise_std": mean_noise}
