import torch
from model import PrunableLinear

def compute_sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # L0 approximation (encourages hard pruning)
            loss += torch.sigmoid(module.log_alpha).mean()
    return loss


def compute_sparsity(model, threshold=0.1):
    total = 0
    pruned = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.log_alpha)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100 * pruned / total