"""Gradients that tell apart the arguments an op's answer doesn't show
(generated-parity-test.rkt). A list among the arguments is an int64 tensor."""
import json
import sys

import torch

ROWS = [1, 0, 1]
COLUMN = [[1], [0], [1]]
BAGS = [0, 2]
CASES = [
    ("embedding", [ROWS, -1, False, False]),
    ("embedding", [ROWS, 1, False, False]),
    ("embedding", [ROWS, -1, True, False]),
    ("embedding", [ROWS, -1, False, True]),
    ("gather", [0, COLUMN, False]),
    ("gather", [0, COLUMN, True]),
    ("embedding-bag", [ROWS, BAGS, False, 0, False, None, False]),
    ("embedding-bag", [ROWS, BAGS, True, 0, False, None, False]),
    ("embedding-bag", [ROWS, BAGS, False, 0, True, None, False]),
    ("embedding-bag-padding-idx",
     [ROWS, BAGS, False, 0, False, None, False, 0]),
    ("embedding-bag-padding-idx",
     [ROWS, BAGS, True, 0, False, None, False, 0]),
    ("embedding-bag-padding-idx",
     [ROWS, BAGS, False, 0, True, None, False, 0]),
]
OPS = {
    "embedding": torch.embedding,
    "gather": lambda x, dim, index, sparse: torch.gather(
        x, dim, index, sparse_grad=sparse),
    "embedding-bag": lambda *arguments: torch.embedding_bag(*arguments)[0],
    "embedding-bag-padding-idx":
        lambda *arguments: torch.embedding_bag(*arguments)[0],
}


def gradient(op, arguments):
    x = torch.ones(3, 2, requires_grad=True)
    tensors = [torch.tensor(a) if isinstance(a, list) else a
               for a in arguments]
    OPS[op](x, *tensors).sum().backward()
    return {"op": op,
            "arguments": [a is not None and a for a in arguments],
            "sparse": x.grad.is_sparse,
            "values": x.grad.to_dense().flatten().tolist()}


json.dump([gradient(*case) for case in CASES], sys.stdout)
