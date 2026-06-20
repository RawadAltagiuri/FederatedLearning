import torch
import torch.nn as nn

from fedldp.dp import get_flat_params


def local_train(model, data, lr, epochs, batch_size, device, momentum, clip):
    x_all, y_all = data
    x_all = x_all.to(device)
    y_all = y_all.to(device)
    n = x_all.size(0)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    for _ in range(epochs):
        order = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_all[idx]), y_all[idx])
            loss.backward()
            if clip is not None:
                clip_gradients(model, clip)
            optimizer.step()

    return get_flat_params(model)


def clip_gradients(model, clip):
    for p in model.parameters():
        if p.grad is not None:
            p.grad.div_(max(1.0, p.grad.norm(2).item() / clip))


def noise_scaler(prev_c, c_g, global_vec, local_vec, local_epochs, lr):
    distance = (global_vec - local_vec).norm(2).item()
    return 0.6 * abs(prev_c - c_g) + 0.4 * distance / (local_epochs * lr)


def apply_direction(local_vec, local_prev, global_prev, global_prev2, alpha):
    move_local = local_vec - local_prev
    move_global = global_prev - global_prev2
    denom = move_local.norm(2) * move_global.norm(2) + 1e-4
    direction = alpha * (move_local * move_global) / denom
    return local_vec * (1.0 + direction)
