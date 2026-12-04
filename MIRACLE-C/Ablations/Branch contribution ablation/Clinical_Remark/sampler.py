import math
import numpy as np
from torch.utils.data import Sampler

class Custom_sampler(Sampler):
    def __init__(self, labels, batch_size, drop_last=False, seed=42):
        self.labels      = np.asarray(labels).astype(int)
        self.batch_size  = batch_size
        self.drop_last   = drop_last
        self.seed        = seed
        self.epoch       = 0
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]
        self.batch_sizes = self._compute_batch_sizes()
        n_batches        = len(self.batch_sizes)
        if len(self.pos_indices) < n_batches:
            raise ValueError("Not enough positive samples to put one in every batch without replacement.")
        if len(self.neg_indices) < n_batches:
            raise ValueError("Not enough negative samples to put one in every batch without replacement.")
    def _compute_batch_sizes(self):
        N = len(self.labels)
        B = self.batch_size
        if self.drop_last:
            n_batches = N // B
            return [B] * n_batches
        n_full, remainder = divmod(N, B)
        batch_sizes       = [B] * n_full
        if remainder == 0:
            return batch_sizes
        if remainder == 1:
            if n_full == 0 or B <= 2:
                raise ValueError("Cannot construct mixed-class batches with the requested batch size.")
            batch_sizes[-1] = B - 1
            batch_sizes.append(2)
        else:
            batch_sizes.append(remainder)
        return batch_sizes
    def __len__(self):
        return len(self.batch_sizes)
    def __iter__(self):
        rng          = np.random.default_rng(self.seed + self.epoch)
        pos          = rng.permutation(self.pos_indices)
        neg          = rng.permutation(self.neg_indices)
        n_batches    = len(self.batch_sizes)
        reserved_pos = pos[:n_batches]
        reserved_neg = neg[:n_batches]
        remaining    = np.concatenate([pos[n_batches:], neg[n_batches:]])
        rng.shuffle(remaining)
        pointer = 0
        for batch_idx, current_batch_size in enumerate(self.batch_sizes):
            batch       = [int(reserved_pos[batch_idx]), int(reserved_neg[batch_idx])]
            n_remaining = current_batch_size - 2
            if n_remaining > 0:
                extra = remaining[pointer:pointer + n_remaining]
                batch.extend(extra.tolist())
                pointer += n_remaining
            rng.shuffle(batch)
            yield batch
        self.epoch += 1