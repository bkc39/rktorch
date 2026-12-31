"""Twin of examples/tutorials/polynomial.rkt: every program but the dynamic
net, whose terms Python's and Racket's own generators choose.  Each program
draws its weights after torch.manual_seed(0).  Prints JSON: a program's last
loss after the steps given as the first argument, 200 if there is none."""

import json
import math
import sys

import numpy as np
import torch

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def sine_curve():
    x = torch.linspace(-math.pi, math.pi, 2000)
    return x, torch.sin(x)


def plain(learning_rate=1e-6):
    x = np.linspace(-math.pi, math.pi, 2000)
    y = np.sin(x)
    a, b, c, d = (torch.randn(()).item() for _ in range(4))
    for _ in range(STEPS):
        y_pred = a + b * x + c * x ** 2 + d * x ** 3
        loss = np.square(y_pred - y).sum()
        grad_y_pred = 2.0 * (y_pred - y)
        a -= learning_rate * grad_y_pred.sum()
        b -= learning_rate * (grad_y_pred * x).sum()
        c -= learning_rate * (grad_y_pred * x ** 2).sum()
        d -= learning_rate * (grad_y_pred * x ** 3).sum()
    return float(loss)


def tensors(learning_rate=1e-6):
    x, y = sine_curve()
    a, b, c, d = (torch.randn(()) for _ in range(4))
    for _ in range(STEPS):
        y_pred = a + b * x + c * x ** 2 + d * x ** 3
        loss = (y_pred - y).pow(2).sum().item()
        grad_y_pred = 2.0 * (y_pred - y)
        a -= learning_rate * grad_y_pred.sum()
        b -= learning_rate * (grad_y_pred * x).sum()
        c -= learning_rate * (grad_y_pred * x ** 2).sum()
        d -= learning_rate * (grad_y_pred * x ** 3).sum()
    return loss


def autograd(learning_rate=1e-5):
    x = torch.linspace(-1, 1, 2000)
    y = torch.exp(x)
    a, b, c, d = weights = [torch.randn((), requires_grad=True) for _ in range(4)]
    for _ in range(STEPS):
        y_pred = a + b * x + c * x ** 2 + d * x ** 3
        loss = (y_pred - y).pow(2).sum()
        loss.backward()
        with torch.no_grad():
            for w in weights:
                w -= learning_rate * w.grad
                w.grad = None
    return loss.item()


def linear_model():
    return torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Flatten(0, 1))


def powers(x):
    return x.unsqueeze(-1).pow(torch.tensor([1, 2, 3]))


def nn(learning_rate=1e-6):
    x, y = sine_curve()
    xx = powers(x)
    model = linear_model()
    loss_fn = torch.nn.MSELoss(reduction="sum")
    for _ in range(STEPS):
        loss = loss_fn(model(xx), y)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for param in model.parameters():
                param -= learning_rate * param.grad
    return loss.item()


def train(model, optimizer, x, y):
    criterion = torch.nn.MSELoss(reduction="sum")
    for _ in range(STEPS):
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def optim():
    x, y = sine_curve()
    model = linear_model()
    return train(model, torch.optim.RMSprop(model.parameters(), lr=1e-3), powers(x), y)


class Polynomial3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.randn(()))
        self.b = torch.nn.Parameter(torch.randn(()))
        self.c = torch.nn.Parameter(torch.randn(()))
        self.d = torch.nn.Parameter(torch.randn(()))

    def forward(self, x):
        return self.a + self.b * x + self.c * x ** 2 + self.d * x ** 3


def module():
    x, y = sine_curve()
    model = Polynomial3()
    return train(model, torch.optim.SGD(model.parameters(), lr=1e-6), x, y)


losses = {}
for name, program in [("fit-plain-racket", plain), ("fit-tensors", tensors),
                      ("fit-autograd", autograd), ("fit-nn", nn),
                      ("fit-optim", optim), ("fit-module", module)]:
    torch.manual_seed(0)
    losses[name] = program()
print(json.dumps(losses))
