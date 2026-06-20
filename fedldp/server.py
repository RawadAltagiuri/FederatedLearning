import torch


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            output = model(x)
            predicted = output.argmax(dim=1)
            correct += (predicted == y).sum().item()
            total += y.size(0)
    return correct / total


def average_vectors(vectors):
    stacked = torch.stack(vectors, dim=0)
    return stacked.mean(dim=0)
