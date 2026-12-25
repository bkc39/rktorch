"""Reads a prediction-writer's directory from Python, for
prediction-writer-parity-test.rkt (P9 of #648).

python read_predictions.py <directory> <out.json> follows the Hugging Face
index as transformers does, reads every entry with safetensors.safe_open and
again with safetensors.torch.load_file, checks each file's run id, and writes the index's metadata and
every entry's dtype, shape and bytes in hex, by name.
"""

import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def packed(t):
    data = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes().hex()
    return {"dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape), "hex": data}


def main():
    directory, out = sys.argv[1], sys.argv[2]
    with open(os.path.join(directory, "predictions.safetensors.index.json")) as f:
        index = json.load(f)
    entries = {}
    for name in sorted(set(index["weight_map"].values())):
        path = os.path.join(directory, name)
        with safe_open(path, framework="pt") as f:
            assert f.metadata() == {"run": index["metadata"]["run"]}
            held = {key: packed(f.get_tensor(key)) for key in f.keys()}
        assert held == {key: packed(t) for key, t in load_file(path).items()}
        assert set(held) == {k for k, v in index["weight_map"].items() if v == name}
        entries.update(held)
    with open(out, "w") as f:
        json.dump({"metadata": index["metadata"], "entries": entries}, f)


if __name__ == "__main__":
    main()
