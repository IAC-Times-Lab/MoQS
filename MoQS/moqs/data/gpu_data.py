"""Training / evaluation windows gathered on the GPU.

The whole standardized series is stored once on the device and every batch is cut out with one
index_select per tensor, instead of slicing each window on the CPU and copying it over (the
torch DataLoader path).  With the small batches used in the experiments that per-window CPU work,
not the model, was the bottleneck.

The batches are exactly those of DataLoader(dataset, batch_size, shuffle, generator): the shuffled
order is drawn with the same RandomSampler and the same generator, including the one draw of the
iterator's base seed that DataLoader makes at the start of every epoch, so a run with the same seed
sees the same windows in the same order (tests/test_v22_gpu.py compares the two paths).
"""
import math

import torch
from torch.utils.data import RandomSampler


class GPUWindowLoader:
    def __init__(self, dataset, data, batch_size, shuffle=False, generator=None):
        """dataset: a ts_data.Windows (origins, L, H, targets, future_ids); data: [T, C] tensor on the device."""
        self.dataset, self.data, self.batch_size = dataset, data, int(batch_size)
        self.shuffle, self.generator = shuffle, generator
        dev = data.device
        self.origins = torch.as_tensor(dataset.origins, dtype=torch.long, device=dev)
        self.off_x = torch.arange(-dataset.L, 0, device=dev)
        self.off_y = torch.arange(dataset.H, device=dev)
        self.targets = torch.as_tensor(list(dataset.targets), dtype=torch.long, device=dev)
        self.future = torch.as_tensor(list(dataset.future_ids), dtype=torch.long, device=dev)

    def __len__(self):
        return math.ceil(len(self.dataset.origins) / self.batch_size)

    def _order(self):
        n = len(self.dataset.origins)
        if not self.shuffle:
            return torch.arange(n, device=self.data.device)
        # DataLoader draws the iterator base seed from its generator before sampling (see module docstring)
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        order = list(RandomSampler(range(n), generator=self.generator))
        return torch.as_tensor(order, dtype=torch.long, device=self.data.device)

    def __iter__(self):
        order = self._order()
        for s in range(0, order.numel(), self.batch_size):
            t = self.origins[order[s:s + self.batch_size]]
            x = self.data[t[:, None] + self.off_x]                                  # [B, L, C]
            rows = self.data[t[:, None] + self.off_y]                               # [B, H, C]
            yield x, rows.index_select(2, self.targets), rows.index_select(2, self.future)
