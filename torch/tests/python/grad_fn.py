"""t.grad_fn.name() for a tensor made each way the Racket test makes one, or
None where t.grad_fn is None."""
import json

import torch
import torch.nn.functional as F


def name(t):
    return None if t.grad_fn is None else t.grad_fn.name()


def leaf():
    return torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)


def moved_under(t):
    view = t.view(-1)
    t.mul_(2)
    return view


def written(t, index, value):
    t[index] = value
    return t


places = torch.tensor([[0, 1], [1, 0]])
diagonal = torch.eye(2, dtype=torch.bool)
x = leaf()
with torch.no_grad():
    unrecorded = x * x
image = x.reshape(1, 1, 2, 2)
y = torch.ones(2, 2)
classes = torch.tensor([1, 0])
CASES = {
    "leaf": x,
    "untracked": x.detach(),
    "of-untracked": x.detach() * 2,
    "no-grad": unrecorded,
    "detached": (x * x).detach(),
    "add": x + x,
    "add-number": x + 1,
    "mul": x * x,
    "mean": x.mean(),
    "matmul": x @ x,
    "matmul-vector": x @ torch.ones(2),
    "view": x.view(-1),
    "transpose": x.transpose(0, 1),
    "sum": x.sum(),
    "sum-dim": x.sum(1),
    "mean-dim": x.mean((0, 1)),
    "max-dim": x.max(1).values,
    "prod-dim": x.prod(0),
    "std": x.std(),
    "amax": x.amax(1),
    "norm": x.norm(),
    "round-decimals": x.round(decimals=1),
    "in-place": (x * x).sub_(x.detach()),
    "in-place-number": (x * x).mul_(3),
    "view-of-changed": moved_under(x * 1),
    "to-float64": x.to(torch.float64),
    "diag-of-vector": x[0].diag(),
    "diag-of-matrix": x.diag(),
    "scatter": x.scatter(1, places, x),
    "scatter-number": x.scatter(1, places, 2),
    "repeat-interleave": x.repeat_interleave(2),
    "repeat-interleave-dim": x.repeat_interleave(2, 0),
    "repeat-interleave-counts": x.repeat_interleave(torch.tensor([1, 2]), 0),
    "split": x.split(1)[0],
    "split-sizes": x.split([1, 1])[0],
    "split-with-sizes": x.split_with_sizes([1, 1])[0],
    "chunk": x.chunk(2)[0],
    "unbind": x.unbind()[0],
    "repeat": x.repeat(2, 1),
    "expand": x.expand(3, 2, 2),
    "meshgrid": torch.meshgrid(x[0], x[1], indexing="ij")[0],
    "clone": x.clone(),
    "unique": x.unique(),
    "ref-all": x[...],
    "ref-pair": x[[0, 1], [1, 0]],
    "ref-vector": x[[1, 0]],
    "ref-matrix": x[places],
    "ref-mask": x[x > 2],
    "ref!-pair": written(x * 1, ([0, 1], [1, 0]), 9),
    "ref!-vector": written(x * 1, [1], 9),
    "ref!-mask": written(x * 1, diagonal, 9),
    "ref!-mask-one": written(x * 1, diagonal, torch.tensor(9)),
    "ref!-mask-each": written(x * 1, diagonal, torch.tensor([9.0, 8.0])),
    "bmm": torch.bmm(x[None], x[None]),
    "outer": torch.outer(x[0], x[1]),
    "linalg-cross": torch.linalg.cross(x.reshape(-1)[:3], x.reshape(-1)[:3]),
    "linalg-det": torch.linalg.det(x),
    "linalg-inv": torch.linalg.inv(x),
    "linalg-solve": torch.linalg.solve(x, x[0]),
    "linalg-svd": torch.linalg.svd(x).U,
    "einsum": torch.einsum("ij->ji", x),
    "elu": F.elu(x),
    "softplus": F.softplus(x),
    "cosine-similarity": F.cosine_similarity(x, x),
    "pixel-shuffle": F.pixel_shuffle(x.reshape(4, 1, 1), 2),
    "avg-pool1d": F.avg_pool1d(x, 2),
    "pad": F.pad(x, (1, 1)),
    "pad-reflect": F.pad(x, (1, 1), mode="reflect"),
    "pad-replicate": F.pad(x, (1, 1), mode="replicate"),
    "pad-circular": F.pad(x, (1, 1), mode="circular"),
    "interpolate": F.interpolate(image, size=3),
    "interpolate-area": F.interpolate(image, size=1, mode="area"),
    "interpolate-bicubic": F.interpolate(image, size=3, mode="bicubic"),
    "interpolate-antialias": F.interpolate(image, size=3, mode="bilinear",
                                           antialias=True),
    "unsqueeze-in-place": (x * x).unsqueeze_(0),
    "mse-loss": F.mse_loss(x, y),
    "l1-loss": F.l1_loss(x, y),
    "smooth-l1-loss": F.smooth_l1_loss(x, y),
    "smooth-l1-loss-0": F.smooth_l1_loss(x, y, beta=0),
    "huber-loss": F.huber_loss(x, y),
    "kl-div": F.kl_div(x, y, reduction="sum"),
    "kl-div-none": F.kl_div(x, y, reduction="none"),
    "kl-div-batchmean": F.kl_div(x, y, reduction="batchmean"),
    "binary-cross-entropy": F.binary_cross_entropy(x.sigmoid(), y.sigmoid()),
    "binary-cross-entropy-with-logits":
        F.binary_cross_entropy_with_logits(x, y.sigmoid()),
    "cross-entropy": F.cross_entropy(x, classes),
    "cross-entropy-image": F.cross_entropy(x.reshape(1, 2, 1, 2),
                                           classes.reshape(1, 1, 2)),
    "cross-entropy-probabilities": F.cross_entropy(x, y.sigmoid()),
    "cross-entropy-smoothed": F.cross_entropy(x, classes, label_smoothing=0.1),
    "nll-loss": F.nll_loss(x, classes),
}
print(json.dumps({key: name(t) for key, t in CASES.items()}))
