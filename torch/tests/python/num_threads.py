"""Intra-op thread counts under OMP_NUM_THREADS=3.

The twin of torch/tests/num-threads-parity-test.rkt (P1): main's starting
count, main's count after set_num_threads(2), a fresh threading.Thread's
count, the counts a DataLoader worker and a workers-0 loader read in
__getitem__, and main's count after those epochs.
"""
import json
import threading

import torch
from torch.utils.data import DataLoader, Dataset


class Reads(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return torch.get_num_threads()


def counts(workers):
    loader = DataLoader(
        Reads(),
        batch_size=2,
        num_workers=workers,
        collate_fn=list,
        multiprocessing_context="forkserver" if workers else None,
    )
    return sorted({n for batch in loader for n in batch})


def fresh_thread():
    seen = []
    t = threading.Thread(target=lambda: seen.append(torch.get_num_threads()))
    t.start()
    t.join()
    return seen[0]


if __name__ == "__main__":
    default = torch.get_num_threads()
    torch.set_num_threads(2)
    after_set = torch.get_num_threads()
    fresh = fresh_thread()
    worker_counts = counts(2)
    w0_counts = counts(0)
    print(
        json.dumps(
            {
                "default": default,
                "after_set": after_set,
                "fresh_thread": fresh,
                "worker_counts": worker_counts,
                "w0_counts": w0_counts,
                "main_after_epoch": torch.get_num_threads(),
            }
        )
    )
