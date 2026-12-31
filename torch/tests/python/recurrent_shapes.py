"""What nn.LSTM, nn.GRU and nn.RNN accept, and the message each wrong shape raises.

A null message is an accepted call. Unbatched rank-2 inputs, which the Racket
layers do not take, appear only with a rank-3 state, which PyTorch refuses.
"""
import json
import torch
import torch.nn as nn

T, N, IN, H = 5, 2, 3, 4


def case(layer, shape, states, num_layers=1, bidirectional=False,
         batch_first=False):
    m = getattr(nn, layer)(IN, H, num_layers=num_layers,
                           bidirectional=bidirectional,
                           batch_first=batch_first)
    hx = [torch.zeros(s) for s in states]
    message = None
    try:
        m(torch.zeros(shape), *([tuple(hx) if layer == "LSTM" else hx[0]]
                                if hx else []))
    except (RuntimeError, ValueError) as e:
        message = str(e)
    return {
        "layer": layer,
        "num_layers": num_layers,
        "bidirectional": bidirectional,
        "batch_first": batch_first,
        "input": list(shape),
        "states": [list(s) for s in states],
        "rank": any(len(s) != 3 for s in [shape, *states]),
        "message": message,
    }


def cases():
    for batch_first in (False, True):
        for num_layers, bidirectional in ((1, False), (2, False), (1, True),
                                          (2, True)):
            kw = dict(num_layers=num_layers, bidirectional=bidirectional,
                      batch_first=batch_first)
            x = (T, N, IN)
            depth = num_layers * (2 if bidirectional else 1)
            batch, steps = (T, N) if batch_first else (N, T)
            good = (depth, batch, H)
            wrong = [(depth, steps, H), (depth, 1, H), (depth + 1, batch, H),
                     (depth, batch, H - 1), (depth, batch, H + 1),
                     (batch, H), (1, depth, batch, H)]
            for bad in [good, *wrong]:
                yield case("GRU", x, [bad], **kw)
                yield case("RNN", x, [bad], **kw)
                yield case("LSTM", x, [bad, good], **kw)
                yield case("LSTM", x, [good, bad], **kw)
                yield case("LSTM", x, [bad, bad], **kw)
            yield case("LSTM", x, [wrong[0], wrong[1]], **kw)
            yield case("LSTM", x, [wrong[1], wrong[0]], **kw)
            for layer, count in (("LSTM", 2), ("GRU", 1), ("RNN", 1)):
                yield case(layer, x, [], **kw)
                for width in (1, IN - 1, IN + 1):
                    yield case(layer, (T, N, width), [], **kw)
                    yield case(layer, (T, N, width), [good] * count, **kw)
                    yield case(layer, (T, N, width), [wrong[0]] * count, **kw)
                for shape in ((T, IN), (1, T, N, IN)):
                    yield case(layer, shape, [good] * count, **kw)


print(json.dumps({"cases": list(cases())}))
