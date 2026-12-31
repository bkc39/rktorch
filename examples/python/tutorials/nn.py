"""Twin of examples/tutorials/nn.rkt: the tutorial's refactorings one after
another from one seed, on the committed MNIST fixture for two epochs, or, given
the Racket script's cache directory and a number of epochs, on MNIST.  Prints
JSON: what each stage reached on the validation rows."""

import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

import idx

bs = 64
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 2

if len(sys.argv) > 1:
    n = 50000
    images, y = idx.tensors(os.path.join(sys.argv[1], "train-images-idx3-ubyte.gz"),
                            os.path.join(sys.argv[1], "train-labels-idx1-ubyte.gz"))
else:
    n = 192
    images, y = idx.tensors(os.path.join(idx.FIXTURES, "mnist-256-images-idx3-ubyte"),
                            os.path.join(idx.FIXTURES, "mnist-256-labels-idx1-ubyte"))
x = images.flatten(1)
x_train, y_train, x_valid, y_valid = x[:n], y[:n], x[n:], y[n:]


def log_softmax(x):
    return x - x.exp().sum(-1).log().unsqueeze(-1)


def nll(input, target):
    return -input[range(target.shape[0]), target].mean()


def accuracy(out, yb):
    return (torch.argmax(out, dim=1) == yb).float().mean()


def batches():
    for _ in range(epochs):
        for start in range(0, n, bs):
            yield x_train[start:start + bs], y_train[start:start + bs]


def fit_from_scratch(lr=0.5):
    weights = torch.randn(784, 10) / math.sqrt(784)
    weights.requires_grad_()
    bias = torch.zeros(10, requires_grad=True)

    def model(xb):
        return log_softmax(xb @ weights + bias)

    for xb, yb in batches():
        nll(model(xb), yb).backward()
        with torch.no_grad():
            weights -= weights.grad * lr
            bias -= bias.grad * lr
            weights.grad.zero_()
            bias.grad.zero_()
    return model


class MnistLogisticParameters(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(784, 10) / math.sqrt(784))
        self.bias = nn.Parameter(torch.zeros(10))

    def forward(self, xb):
        return xb @ self.weights + self.bias


def fit_parameters(model, lr=0.5):
    for xb, yb in batches():
        F.cross_entropy(model(xb), yb).backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= p.grad * lr
            model.zero_grad()


class MnistLogistic(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(784, 10)

    def forward(self, xb):
        return self.lin(xb)


def fit_optimizer(model, lr=0.5):
    opt = optim.SGD(model.parameters(), lr=lr)
    for xb, yb in batches():
        F.cross_entropy(model(xb), yb).backward()
        opt.step()
        opt.zero_grad()


def fit_dataset(model, train_ds, lr=0.5):
    opt = optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        for start in range(0, n, bs):
            xb, yb = train_ds[start:start + bs]
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
            opt.zero_grad()


def fit_dataloader(model, train_dl, lr=0.5):
    opt = optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, yb in train_dl:
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
            opt.zero_grad()


def get_data(train_ds, valid_ds, bs):
    return (DataLoader(train_ds, batch_size=bs, shuffle=True),
            DataLoader(valid_ds, batch_size=bs * 2))


def fit_and_validate(model, train_dl, valid_dl, lr=0.5):
    opt = optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for xb, yb in train_dl:
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
            opt.zero_grad()
        model.eval()
        with torch.no_grad():
            valid_loss = sum(F.cross_entropy(model(xb), yb) for xb, yb in valid_dl)
    return (valid_loss / len(valid_dl)).item()


def loss_batch(model, loss_func, xb, yb, opt=None):
    loss = loss_func(model(xb), yb)
    if opt is not None:
        loss.backward()
        opt.step()
        opt.zero_grad()
    return loss.item(), len(xb)


def fit(model, train_dl, valid_dl, lr=0.1, momentum=0.9):
    opt = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    for _ in range(epochs):
        model.train()
        for xb, yb in train_dl:
            loss_batch(model, F.cross_entropy, xb, yb, opt)
        model.eval()
        with torch.no_grad():
            losses, nums = zip(*[loss_batch(model, F.cross_entropy, xb, yb)
                                 for xb, yb in valid_dl])
    return sum(loss * num for loss, num in zip(losses, nums)) / sum(nums)


class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(16, 10, kernel_size=3, stride=2, padding=1)

    def forward(self, xb):
        xb = xb.view(-1, 1, 28, 28)
        xb = F.relu(self.conv1(xb))
        xb = F.relu(self.conv2(xb))
        xb = F.relu(self.conv3(xb))
        xb = F.avg_pool2d(xb, 4)
        return xb.view(-1, xb.size(1))


class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


def convolutions():
    return [nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 10, kernel_size=3, stride=2, padding=1), nn.ReLU()]


def cnn_on_flat_rows():
    return nn.Sequential(Lambda(lambda x: x.view(-1, 1, 28, 28)), *convolutions(),
                         nn.AvgPool2d(4), Lambda(lambda x: x.view(x.size(0), -1)))


def cnn():
    return nn.Sequential(*convolutions(), nn.AdaptiveAvgPool2d(1),
                         Lambda(lambda x: x.view(x.size(0), -1)))


class WrappedDataLoader:
    def __init__(self, dl, func):
        self.dl = dl
        self.func = func

    def __len__(self):
        return len(self.dl)

    def __iter__(self):
        for b in self.dl:
            yield self.func(*b)


device = (torch.accelerator.current_accelerator().type
          if len(sys.argv) > 1 and torch.accelerator.is_available() else "cpu")


def preprocess(x, y):
    return x.view(-1, 1, 28, 28), y


def preprocess_on_device(x, y):
    return x.view(-1, 1, 28, 28).to(device), y.to(device)


def valid_loss(model):
    with torch.no_grad():
        return F.cross_entropy(model(x_valid), y_valid).item()


torch.manual_seed(0)
results = {}
scratch = fit_from_scratch()
with torch.no_grad():
    results["from scratch, accuracy"] = accuracy(scratch(x_valid), y_valid).item()
    results["from scratch"] = nll(scratch(x_valid), y_valid).item()

train_ds, valid_ds = TensorDataset(x_train, y_train), TensorDataset(x_valid, y_valid)
train_dl, valid_dl = get_data(train_ds, valid_ds, bs)
images = [WrappedDataLoader(dl, preprocess) for dl in (train_dl, valid_dl)]
on_device = [WrappedDataLoader(dl, preprocess_on_device) for dl in (train_dl, valid_dl)]
image_cnn = cnn()

model = MnistLogisticParameters()
fit_parameters(model)
results["nn.Parameter"] = valid_loss(model)
model = MnistLogistic()
fit_optimizer(model)
results["nn.Linear and optim"] = valid_loss(model)
model = MnistLogistic()
fit_dataset(model, train_ds)
results["TensorDataset"] = valid_loss(model)
model = MnistLogistic()
fit_dataloader(model, DataLoader(train_ds, batch_size=bs))
results["DataLoader"] = valid_loss(model)
results["validation"] = fit_and_validate(MnistLogistic(), train_dl, valid_dl)
results["fit"] = fit(MnistLogistic(), train_dl, valid_dl, lr=0.5, momentum=0.0)
results["CNN"] = fit(MnistCNN(), train_dl, valid_dl)
results["nn.Sequential"] = fit(cnn_on_flat_rows(), train_dl, valid_dl)
results["wrapped DataLoader"] = fit(image_cnn, *images)
results["accelerator"] = fit(image_cnn.to(device), *on_device)
print(json.dumps(results))
