"""torch.optim's add_param_group on the seeded 4-8-2 MLP of 04_mlp.py: the
flattened parameters after five steps, fc2 joining after step 2, with
foreach=False, foreach=True and fused=True. Group 0's settings are rewritten
before the join, so a default taken from them would show.
Then every scheduler's rates over ten steps, a second group joining after
step 2; a step that raises ends its list with "raises". Then each scheduler's
state loaded into one built with the second group joined or declared up front,
with and without the optimizer's state.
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


def stepped_rates(opt, sched, steps, after=lambda n: None):
    out = []
    for n in range(1, steps + 1):
        opt.step()
        try:
            sched.step()
        except (KeyError, ValueError):
            return out + ["raises"]
        out.append([g["lr"] for g in opt.param_groups])
        after(n)
    return out


def parameters():
    return [nn.Parameter(torch.zeros(n)) for n in (1, 2)]


def joined(make):
    first, second = parameters()
    opt = torch.optim.SGD([first], lr=1.0)
    return opt, make(opt), lambda: opt.add_param_group({"params": [second], "lr": 0.5})


def declared(make):
    first, second = parameters()
    opt = torch.optim.SGD([{"params": [first]}, {"params": [second], "lr": 0.5}], lr=1.0)
    return opt, make(opt), lambda: None


def rates(make):
    opt, sched, join = joined(make)
    return stepped_rates(opt, sched, 10, lambda n: n == 2 and join())


def resumed(make, source, rebuild, after, optimizer):
    opt, sched, join = source(make)
    stepped_rates(opt, sched, 2)
    join()
    reached = stepped_rates(opt, sched, after)
    if "raises" in reached:
        return reached
    twin_opt, twin, join = rebuild(make)
    join()
    if optimizer:
        twin_opt.load_state_dict(opt.state_dict())
    twin.load_state_dict(sched.state_dict())
    return stepped_rates(twin_opt, twin, 4)


sources = {"joined": joined, "declared": declared}


def sequence_rates(source=joined, later=lambda o: None):
    opt, schedules, join = source(lambda o: [step(o), exponential(o)])
    join()
    later(opt)
    try:
        return stepped_rates(opt, S.SequentialLR(opt, schedules, [3]), 4)
    except KeyError:
        return ["raises"]


def forget_initial_lr(opt):
    state = opt.state_dict()
    for group in state["param_groups"]:
        del group["initial_lr"]
    opt.load_state_dict(state)


def late_cycle():
    opt, early, join = joined(cycle)
    join()
    cycle(opt)
    return stepped_rates(opt, early, 12)


print(json.dumps({
    "trained": {name: {mode: trained(cls, kwargs, group_kwargs, mode)
                       for mode in modes if mode != "fused" or fusable}
                for name, (cls, kwargs, group_kwargs, fusable) in configs.items()},
    "rates": {name: rates(make) for name, make in schedulers.items()},
    "resumed": [{"name": name, "source": source, "rebuild": rebuild, "after": after,
                 "optimizer": optimizer,
                 "rates": resumed(make, sources[source], sources[rebuild], after, optimizer)}
                for name, make in schedulers.items() for source in sources
                for rebuild in sources for after in range(3) for optimizer in (True, False)],
    "late_sequential": sequence_rates(),
    "known_sequential": sequence_rates(later=exponential),
    "declared_sequential": sequence_rates(declared),
    "forgotten_sequential": sequence_rates(declared, forget_initial_lr),
    "late_cycle": late_cycle(),
}))
