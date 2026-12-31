"""Twin of examples/tutorials/names.rkt: the same RNN from the same seed on the
committed fixture, or, given a directory of name files and a number of epochs,
on those.  The minibatches come from torch.randperm, where the tutorial uses
Python's random.shuffle, so that both languages see the same ones.  Prints
JSON: each epoch's average batch loss and the confusion matrix."""

import glob
import json
import os
import string
import sys

import numpy as np
import torch
import torch.nn as nn

allowed_characters = string.ascii_letters + " .,;'" + "_"
n_letters = len(allowed_characters)

HERE = os.path.dirname(os.path.abspath(__file__))
full_run = len(sys.argv) > 1
data_dir = sys.argv[1] if full_run else os.path.join(
    HERE, "..", "..", "tutorials", "fixtures", "names")
n_epoch = int(sys.argv[2]) if full_run else 5
n_batch_size = 64 if full_run else 16


def letter_to_index(letter):
    if letter not in allowed_characters:
        return allowed_characters.find("_")
    return allowed_characters.find(letter)


def line_to_tensor(line):
    tensor = torch.zeros(len(line), 1, n_letters)
    for li, letter in enumerate(line):
        tensor[li][0][letter_to_index(letter)] = 1
    return tensor


data = []
files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
for label, filename in enumerate(files):
    with open(filename, encoding="utf-8") as f:
        for name in f.read().strip().split("\n"):
            data.append((torch.tensor([label]), line_to_tensor(name)))

train_set, test_set = torch.utils.data.random_split(
    data, [.85, .15], generator=torch.Generator().manual_seed(2024))


class CharRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, line_tensor):
        _rnn_out, hidden = self.rnn(line_tensor)
        return self.softmax(self.h2o(hidden[0]))


def train(rnn, training_data, learning_rate, criterion=nn.NLLLoss()):
    all_losses = []
    rnn.train()
    optimizer = torch.optim.SGD(rnn.parameters(), lr=learning_rate)
    for _ in range(n_epoch):
        current_loss = 0
        batches = np.array_split(torch.randperm(len(training_data)).numpy(),
                                 len(training_data) // n_batch_size)
        for batch in batches:
            batch_loss = 0
            for i in batch.tolist():
                label_tensor, text_tensor = training_data[i]
                batch_loss += criterion(rnn(text_tensor), label_tensor)
            batch_loss.backward()
            nn.utils.clip_grad_norm_(rnn.parameters(), 3)
            optimizer.step()
            optimizer.zero_grad()
            current_loss += batch_loss.item() / len(batch)
        all_losses.append(current_loss / len(batches))
    return all_losses


def evaluate(rnn, testing_data):
    confusion = torch.zeros(len(files), len(files))
    rnn.eval()
    with torch.no_grad():
        for label_tensor, text_tensor in testing_data:
            _top_n, top_i = rnn(text_tensor).topk(1)
            confusion[label_tensor.item()][top_i[0].item()] += 1
    return confusion


torch.manual_seed(0)
rnn = CharRNN(n_letters, 128, len(files))
losses = train(rnn, train_set, learning_rate=0.15)
print(json.dumps({"losses": losses, "confusion": evaluate(rnn, test_set).flatten().tolist()}))
