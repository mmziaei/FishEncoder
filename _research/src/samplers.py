import random
from torch.utils.data import Sampler

class PKBatchSampler(Sampler):
    """Yields batches with P identities and K images per identity."""
    def __init__(self, labels, P=32, K=4, num_batches=None):
        self.labels = list(labels); self.P = P; self.K = K
        self.index_by_label = {}
        for idx, y in enumerate(self.labels):
            self.index_by_label.setdefault(y, []).append(idx)
        self.unique_labels = list(self.index_by_label.keys())
        if num_batches is None:
            N = len(self.labels); self.num_batches = max(1, N // (P * K))
        else:
            self.num_batches = int(num_batches)
    def __len__(self): return self.num_batches
    def __iter__(self):
        for _ in range(self.num_batches):
            if len(self.unique_labels) >= self.P:
                chosen_labels = random.sample(self.unique_labels, self.P)
            else:
                chosen_labels = random.choices(self.unique_labels, k=self.P)
            batch = []
            for y in chosen_labels:
                pool = self.index_by_label[y]
                if len(pool) >= self.K:
                    batch.extend(random.sample(pool, self.K))
                else:
                    batch.extend(random.choices(pool, k=self.K))
            random.shuffle(batch); yield batch
