import math

import torch


def get_flat_params(model):
    parts = []
    for p in model.parameters():
        parts.append(p.detach().view(-1))
    return torch.cat(parts)

def set_flat_params(model, flat):
    offset = 0
    for p in model.parameters():
        count = p.numel()
        chunk = flat[offset:offset + count].view_as(p)
        p.data.copy_(chunk)
        offset += count




def cal_sensitivity(lr, clip, dataset_size):
    return 2.0 * lr * clip / dataset_size





def gaussian_scale(c_i, epsilon, delta, sensitivity):
    return math.sqrt(2.0 * math.log(1.25 / (delta * c_i))) * sensitivity / epsilon


def gaussian_noise(shape, scale, device):
    return torch.randn(shape, device=device) * scale
