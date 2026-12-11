"""Historical distribution summaries computed using observed patches only."""
import torch
from torch import nn

class PatchDistributionEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, patches):
        low = torch.quantile(patches, 0.1, dim=-1)
        median = torch.quantile(patches, 0.5, dim=-1)
        high = torch.quantile(patches, 0.9, dim=-1)
        spread = patches.std(dim=-1, unbiased=False)
        slope = patches[..., -1] - patches[..., 0]
        center = patches.mean(dim=-1)
        return self.projection(torch.stack((low, median, high, spread, slope, center), dim=-1))
