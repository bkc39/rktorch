"""The IDX files the basics and nn twins read: the committed fixtures, or the
gzipped archives a full run of the Racket script left in its cache."""

import gzip
import os

import torch

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "..", "torch", "vision", "fixtures")


def read(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
        bs = f.read()
    rank = bs[3]
    dims = [int.from_bytes(bs[4 + 4 * i:8 + 4 * i], "big") for i in range(rank)]
    return torch.frombuffer(bytearray(bs[4 + 4 * rank:]), dtype=torch.uint8).reshape(dims)


def tensors(images, labels):
    return read(images).unsqueeze(1).float().div(255.0), read(labels).long()
