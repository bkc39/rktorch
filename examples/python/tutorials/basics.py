"""Twin of examples/tutorials/basics.rkt: the same model from the same seed,
trained on the committed Fashion-MNIST fixture for three epochs, or, given the
Racket script's cache directory and a number of epochs, on the whole set.
Prints JSON: the test accuracy and average loss after each epoch."""

import json
import os
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import idx


def split(prefix, count):
    if len(sys.argv) > 1:
        paths = [f"{sys.argv[1]}/{prefix}-{kind}-ubyte.gz"
                 for kind in ("images-idx3", "labels-idx1")]
    else:
        paths = [os.path.join(idx.FIXTURES, "fashion-mnist", f"{prefix}-{count}-{kind}-ubyte")
                 for kind in ("images-idx3", "labels-idx1")]
    return TensorDataset(*idx.tensors(*paths))


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.linear_relu_stack(self.flatten(x))


def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    for X, y in dataloader:
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def test_loop(dataloader, model, loss_fn):
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    return [correct / len(dataloader.dataset), test_loss / len(dataloader)]


torch.manual_seed(0)
train_dataloader = DataLoader(split("train", 512), batch_size=64)
test_dataloader = DataLoader(split("t10k", 128), batch_size=64)
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
epochs = []
for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    train_loop(train_dataloader, model, loss_fn, optimizer)
    epochs.append(test_loop(test_dataloader, model, loss_fn))
print(json.dumps({"epochs": epochs}))
