import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.weight_logvar = nn.Parameter(torch.full((out_features, in_features), -3.0))

        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.full((out_features,), -3.0))

    def forward(self, x):

        # clamp for stability
        weight_logvar = torch.clamp(self.weight_logvar, -10, 2)
        bias_logvar = torch.clamp(self.bias_logvar, -10, 2)

        weight_std = torch.exp(0.5 * weight_logvar)
        bias_std = torch.exp(0.5 * bias_logvar)

        weight = self.weight_mu + weight_std * torch.randn_like(weight_std)
        bias = self.bias_mu + bias_std * torch.randn_like(bias_std)

        return F.linear(x, weight, bias)

    def kl_loss(self):

        weight_logvar = torch.clamp(self.weight_logvar, -10, 2)
        bias_logvar = torch.clamp(self.bias_logvar, -10, 2)

        kl = -0.5 * torch.sum(
            1 + weight_logvar - self.weight_mu.pow(2) - weight_logvar.exp()
        )
        kl += -0.5 * torch.sum(
            1 + bias_logvar - self.bias_mu.pow(2) - bias_logvar.exp()
        )

        return kl / (self.weight_mu.numel())  # normalize