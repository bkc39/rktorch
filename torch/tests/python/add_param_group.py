"""torch.optim's add_param_group on the seeded 4-8-2 MLP of 04_mlp.py: the
flattened parameters after five steps, fc2 joining after step 2, with
foreach=False, foreach=True and fused=True. Group 0's settings are rewritten
before the join, so a default taken from them would show.
Then every scheduler's rates over ten steps, a second group joining after
step 2; a step that raises ends its list with "raises".
CPU only. The Racket twin is add-param-group-parity-test.rkt."""
import json
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


configs = {
    "sgd_momentum": (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9},
                     {"weight_decay": 0.1}, True),
    "adam": (torch.optim.Adam, {"lr": 0.02, "weight_decay": 0.01},
             {"betas": (0.8, 0.99)}, True),
    "adamw": (torch.optim.AdamW, {"lr": 0.05}, {"lr": 2e-3}, True),
    "rmsprop": (torch.optim.RMSprop, {"lr": 0.01, "momentum": 0.5},
                {"alpha": 0.9}, False),
}
modes = {"loop": {"foreach": False}, "foreach": {"foreach": True},
         "fused": {"fused": True}}


def trained(cls, kwargs, group_kwargs, mode):
    torch.manual_seed(0)
    model = MLP()
    x = torch.randn(16, 4)
    y = torch.randn(16, 2)
    opt = cls(model.fc1.parameters(), **kwargs, **modes[mode])
    for n in range(1, 6):
        model.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()
        if n == 2:
            opt.param_groups[0]["lr"] = 0.003
            opt.param_groups[0]["weight_decay"] = 0.2
            opt.add_param_group({"params": list(model.fc2.parameters()), **group_kwargs})
    return torch.cat([p.detach().flatten() for p in model.parameters()]).tolist()


S = torch.optim.lr_scheduler


def chained(*makes):
    return lambda o: S.ChainedScheduler([make(o) for make in makes])


def sequential(milestone, *makes):
    return lambda o: S.SequentialLR(o, [make(o) for make in makes], [milestone])


step = lambda o: S.StepLR(o, 2, 0.5)
exponential = lambda o: S.ExponentialLR(o, 0.5)
linear = lambda o: S.LinearLR(o, 0.1, total_iters=6)
cosine = lambda o: S.CosineAnnealingLR(o, 12, eta_min=0.01)
by_lambda = lambda o: S.LambdaLR(o, lambda t: 0.5 ** t)
restarts = lambda o: S.CosineAnnealingWarmRestarts(o, 3)
cycle = lambda o: S.OneCycleLR(o, 1.0, total_steps=12, cycle_momentum=False)

schedulers = {
    "step": step,
    "multi_step": lambda o: S.MultiStepLR(o, [3, 5], 0.5),
    "exponential": exponential,
    "linear": linear,
    "cosine": cosine,
    "cosine_past_t_max": lambda o: S.CosineAnnealingLR(o, 4),
    "lambda": by_lambda,
    "warm_restarts": restarts,
    "one_cycle": cycle,
    "chained": chained(step, exponential),
    "chained_lambda": chained(step, by_lambda),
    "sequential_crossed": sequential(1, linear, cosine),
    "sequential_step": sequential(4, linear, step),
    "sequential_restarts": sequential(4, step, restarts),
    "sequential_one_cycle": sequential(4, step, cycle),
}


def rates(make):
    first, second = (nn.Parameter(torch.zeros(n)) for n in (1, 2))
    opt = torch.optim.SGD([first], lr=1.0)
    sched = make(opt)
    out = []
    for n in range(1, 11):
        opt.step()
        try:
            sched.step()
        except (KeyError, ValueError):
            return out + ["raises"]
        out.append([g["lr"] for g in opt.param_groups])
        if n == 2:
            opt.add_param_group({"params": [second], "lr": 0.5})
    return out


def late_sequential():
    first, second = (nn.Parameter(torch.zeros(n)) for n in (1, 2))
    opt = torch.optim.SGD([first], lr=1.0)
    schedules = [step(opt), exponential(opt)]
    opt.add_param_group({"params": [second], "lr": 0.5})
    try:
        S.SequentialLR(opt, schedules, [2])
    except KeyError:
        return "raises"
    return "builds"


print(json.dumps({
    "trained": {name: {mode: trained(cls, kwargs, group_kwargs, mode)
                       for mode in modes if mode != "fused" or fusable}
                for name, (cls, kwargs, group_kwargs, fusable) in configs.items()},
    "rates": {name: rates(make) for name, make in schedulers.items()},
    "late_sequential": late_sequential(),
}))
