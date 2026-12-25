"""Gradients that tell apart the arguments an op's answer doesn't show
(generated-parity-test.rkt). A list among the arguments is an int64 tensor."""
import json
import sys

import torch

ROWS = [1, 0, 1]
COLUMN = [[1], [0], [1]]
CASES = [
    ("embedding", [ROWS, -1, False, False]),
    ("embedding", [ROWS, 1, False, False]),
    ("embedding", [ROWS, -1, True, False]),
    ("embedding", [ROWS, -1, False, True]),
    ("gather", [0, COLUMN, False]),
    ("gather", [0, COLUMN, True]),
]
OPS = {
    "embedding": torch.embedding,
    "gather": lambda x, dim, index, sparse: torch.gather(
        x, dim, index, sparse_grad=sparse),
}


def gradient(op, arguments):
    x = torch.ones(3, 2, requires_grad=True)
    tensors = [torch.tensor(a) if isinstance(a, list) else a
               for a in arguments]
    OPS[op](x, *tensors).sum().backward()
    return {"op": op, "arguments": arguments, "sparse": x.grad.is_sparse,
            "values": x.grad.to_dense().flatten().tolist()}


json.dump([gradient(*case) for case in CASES], sys.stdout)
