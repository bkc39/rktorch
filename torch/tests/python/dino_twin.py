"""The trace of examples/python/19_dino.py that examples/test/19-dino.rkt holds
the Racket trainer to.

    python3 torch/tests/python/dino_twin.py [OUT] [--schedule-stride N]

writes 19-dino-twin.json and 19-dino-twin.safetensors into OUT, by default
examples/test/, where they are committed. The trace is of the recipe's own
main(), in float32 on the CPU, at the sizes in SMALL: three epochs of two
steps. Only what main() reads is replaced: the data by the first BATCH * STEPS
records of the CIFAR-10 fixture, the random views by fixed_views of batch i at
step i of each epoch, and the kNN and linear probes by stubs. The epoch means
of METRICS are the ones main() writes to metrics.jsonl. The rest of the file
comes from the recipe at its own sizes: its constants, its parameter count, its
schedules every N steps, and a sample of multi_crop on the fixture.

The safetensors file holds the student before training and after every step, the
teacher and the centre after every step, each network as one row in the order of
the JSON's `parameters`, under the Racket names.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "..", "..", "examples")
FIXTURE = os.path.join(HERE, "..", "..", "vision", "fixtures",
                       "cifar10-256.bin")
RECORD = 3073
EPOCHS = 3
STEPS = 2
CORNERS = ((0, 0), (0, 16), (16, 0), (16, 16), (8, 8), (4, 12))
SMALL = {"DIM": 8, "DEPTH": 2, "HEADS": 2, "HEAD_HIDDEN": 16, "BOTTLENECK": 8,
         "PROTOTYPES": 16, "BATCH": 16, "BASE_LR": 0.08, "WARMUP_EPOCHS": 1,
         "TEACHER_TEMP_EPOCHS": 2}
CONFIG = {"patch": "PATCH", "width": "DIM", "depth": "DEPTH", "heads": "HEADS",
          "head-width": "HEAD_HIDDEN", "bottleneck": "BOTTLENECK",
          "prototypes": "PROTOTYPES", "batch": "BATCH", "lr": "BASE_LR",
          "warmup-epochs": "WARMUP_EPOCHS",
          "temp-epochs": "TEACHER_TEMP_EPOCHS"}
METRICS = {"train/loss": "loss", "train/teacher-entropy": "teacher_entropy",
           "train/mean-entropy": "mean_entropy",
           "train/feature-std": "feature_std"}
SAMPLED_IMAGES = 4
SAMPLED_PIXELS = 8


def recipe():
    spec = importlib.util.spec_from_file_location(
        "dino", os.path.join(EXAMPLES, "python", "19_dino.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def images(count):
    with open(FIXTURE, "rb") as f:
        data = f.read(RECORD * count)
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    raw = raw.reshape(-1, RECORD)
    return raw[:, 1:].reshape(-1, 3, 32, 32).clone(), raw[:, 0].long()


def fixed_views(batch, mean, std):
    views = [batch, batch.flip(-1)]
    crops = [batch[:, :, top:top + 16, left:left + 16] for top, left in CORNERS]
    return [(torch.cat(group).float() / 255.0 - mean) / std
            for group in (views, crops)]


def racket_name(name):
    for theirs, ours in (("cls_token", "cls-token"), ("pos_embed", "pos-embed"),
                         ("patch.", "patch-embed.proj."),
                         (".proj.", ".self-attn.out."),
                         (".fc1.", ".linear1."), (".fc2.", ".linear2."),
                         ("last.parametrizations.weight.original1",
                          "last-layer.v")):
        renamed = "self-attn" in name or "patch-embed" in name
        if theirs in name and not renamed:
            name = name.replace(theirs, ours)
    return name


def racket_state(net):
    """The network's parameters under the Racket names, less the frozen gain."""
    state = {}
    for name, p in net.named_parameters():
        p = p.detach().clone()
        if name.endswith("original0"):
            torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=1e-6)
        elif ".qkv." in name:
            for part, third in zip(("query", "key", "value"), p.chunk(3)):
                state[name.replace("qkv", f"self-attn.{part}")] = third
        else:
            state[racket_name(name)] = p
    return dict(sorted(state.items()))


def row(net):
    return torch.cat([p.reshape(-1) for p in racket_state(net).values()])


class Trace:
    def __init__(self, module):
        self.module = module
        self.events = {k: [] for k in (
            "lr", "weight-decay", "momentum", "teacher-temp", "loss",
            "grad-norm", "last-layer-gradient?", "teacher-gradient?")}
        self.students, self.teachers, self.centers = [], [], []

    def patches(self):
        trace, module = self, self.module
        dino, dino_loss, ema_ = module.DINO, module.dino_loss, module.ema_
        clip, adamw = torch.nn.utils.clip_grad_norm_, torch.optim.AdamW
        data = images(module.BATCH * STEPS)
        zeros = torch.zeros(len(data[0]), module.DIM)
        everything = torch.arange(len(data[0]))

        def make_dino():
            net = dino()
            trace.students.append(row(net))
            trace.parameters = [[k, list(p.shape)]
                                for k, p in racket_state(net).items()]
            return net

        def multi_crop(_images, _gen, mean, std):
            at = len(trace.events["loss"]) % STEPS * module.BATCH
            return fixed_views(data[0][at:at + module.BATCH], mean, std)

        def loss(student, teacher, center, temp):
            value = dino_loss(student, teacher, center, temp)
            trace.center = center
            trace.events["teacher-temp"].append(temp)
            trace.events["loss"].append(value.item())
            return value

        def clip_grad_norm_(parameters, bound):
            parameters = list(parameters)
            norm = clip(parameters, bound)
            trace.events["grad-norm"].append(norm.item())
            return norm

        class AdamW(adamw):
            def step(self, closure=None):
                for key, theirs in (("lr", "lr"),
                                    ("weight-decay", "weight_decay")):
                    trace.events[key].append(
                        [g[theirs] for g in self.param_groups])
                return super().step(closure)

        def ema(teacher, student, m):
            last = student.head.last.parametrizations.weight.original1
            trace.events["momentum"].append(m)
            trace.events["last-layer-gradient?"].append(last.grad is not None)
            trace.events["teacher-gradient?"].append(
                any(p.grad is not None for p in teacher.parameters()))
            if len(trace.teachers):
                trace.centers.append(trace.center.detach().reshape(-1).clone())
            ema_(teacher, student, m)
            trace.students.append(row(student))
            trace.teachers.append(row(teacher))

        return [mock.patch.multiple(
                    module, DINO=make_dino, multi_crop=multi_crop,
                    dino_loss=loss, ema_=ema,
                    load_cifar10=lambda _root: (data, data),
                    stratified_split=lambda _labels: (everything, everything),
                    features=lambda *_: zeros, knn=lambda *_, **__: 0.0,
                    probe_suite=lambda *_: {}),
                mock.patch.object(torch.nn.utils, "clip_grad_norm_",
                                  clip_grad_norm_),
                mock.patch.object(torch.optim, "AdamW", AdamW)]

    def run(self):
        with (tempfile.TemporaryDirectory() as out,
              contextlib.ExitStack() as stack):
            for patch in self.patches():
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(sys, "argv", [
                "19_dino.py", "--epochs", str(EPOCHS), "--out", out,
                "--device", "cpu", "--precision", "fp32"]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.module.main()
            with open(os.path.join(out, "metrics.jsonl")) as f:
                rows = [json.loads(line) for line in f]
        self.epoch_means = {ours: [row[theirs] for row in rows]
                            for ours, theirs in METRICS.items()}
        self.centers.append(self.center.detach().reshape(-1).clone())


def schedules(module, stride, epochs=200, steps=50000 // 256):
    total = epochs * steps
    at = sorted({*range(0, total, stride), total - 1})
    lr = module.cosine(module.BASE_LR * module.BATCH / 256, module.MIN_LR,
                       epochs, steps, module.WARMUP_EPOCHS)
    wd = module.cosine(*module.WD, epochs, steps)
    momentum = module.cosine(*module.MOMENTUM, epochs, steps)
    return {"epochs": epochs, "epoch-steps": steps, "steps": at,
            "lr": [lr[i] for i in at], "weight-decay": [wd[i] for i in at],
            "momentum": [momentum[i] for i in at],
            "teacher-temp": [module.teacher_temp(i // steps) for i in at]}


def sampled_views(module):
    mean = torch.tensor(module.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(module.STD).view(1, 3, 1, 1)
    views = module.multi_crop(images(SAMPLED_IMAGES)[0],
                              torch.Generator().manual_seed(0), mean, std)
    return [v[:, :, ::SAMPLED_PIXELS, ::SAMPLED_PIXELS].contiguous()
            for v in views]


def config(module):
    return {ours: getattr(module, theirs) for ours, theirs in CONFIG.items()}


def save_safetensors(tensors, path):
    header, at = {}, 0
    for name, t in tensors.items():
        size = t.numel() * 4
        header[name] = {"dtype": "F32", "shape": list(t.shape),
                        "data_offsets": [at, at + size]}
        at += size
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for t in tensors.values():
            f.write(t.contiguous().numpy().tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", nargs="?",
                        default=os.path.join(EXAMPLES, "test"))
    parser.add_argument("--schedule-stride", type=int, default=975)
    args = parser.parse_args()

    full = recipe()
    globals_, locals_ = sampled_views(full)
    facts = {"regenerate": "python3 torch/tests/python/dino_twin.py",
             "torch": torch.__version__,
             "recipe": config(full),
             "recipe-clip": full.CLIP,
             "recipe-parameters": sum(
                 p.numel() for p in full.DINO().parameters()
                 if p.requires_grad),
             "schedules": schedules(full, args.schedule_stride)}

    small = recipe()
    for name, value in SMALL.items():
        setattr(small, name, value)
    trace = Trace(small)
    trace.run()
    facts |= {"config": config(small), "epochs": EPOCHS, "epoch-steps": STEPS,
              "corners": CORNERS, "parameters": trace.parameters,
              **trace.epoch_means, **trace.events}
    with open(os.path.join(args.out, "19-dino-twin.json"), "w") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}"
                                   for k, v in facts.items()) + "\n}\n")
    save_safetensors({"students": torch.stack(trace.students),
                      "teachers": torch.stack(trace.teachers),
                      "centers": torch.stack(trace.centers),
                      "global-views": globals_, "local-views": locals_},
                     os.path.join(args.out, "19-dino-twin.safetensors"))


if __name__ == "__main__":
    main()
