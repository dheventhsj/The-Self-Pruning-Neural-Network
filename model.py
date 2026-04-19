import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

        # gate parameters (log-alpha)
        self.log_alpha = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

    def sample_gate(self):
        # Hard Concrete distribution (simplified)
        noise = torch.rand_like(self.log_alpha)
        s = torch.sigmoid((torch.log(noise) - torch.log(1 - noise) + self.log_alpha))
        return s

    def forward(self, x):
        gates = self.sample_gate()
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def gate_values(self):
        return torch.sigmoid(self.log_alpha)