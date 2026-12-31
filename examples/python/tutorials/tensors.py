"""Twin of examples/tutorials/tensors.rkt: the same sections in the same
order, so the same draws from one seed.  Prints JSON, one list of values per
section."""

import json
import math

import torch


def creating_tensors():
    return torch.empty(3, 4).shape, torch.zeros(2, 3), torch.ones(2, 3)


def random_tensors_and_seeding():
    torch.manual_seed(1729)
    random1, random2 = torch.rand(2, 3), torch.rand(2, 3)
    torch.manual_seed(1729)
    return random1, random2, torch.rand(2, 3), torch.rand(2, 3)


def tensor_shapes():
    x = torch.empty(2, 2, 3)
    return (torch.empty_like(x).shape, torch.zeros_like(x), torch.ones_like(x),
            torch.rand_like(x))


def tensors_from_data():
    return (torch.tensor([[3.1415926, 2.71828], [1.61803, 0.0072897]]),
            torch.tensor((2, 3, 5, 7, 11, 13, 17, 19)),
            torch.tensor(((2, 4, 6), [3, 6, 9])))


def data_types():
    a = torch.ones((2, 3), dtype=torch.int16)
    b = torch.rand((2, 3), dtype=torch.float64) * 20.0
    return a, b, b.to(torch.int32)


def arithmetic():
    ones = torch.zeros(2, 2) + 1
    twos = torch.ones(2, 2) * 2
    threes = (torch.ones(2, 2) * 7 - 1) / 2
    fours = twos ** 2
    return (threes, fours, twos ** 0.5, twos ** torch.tensor([[1, 2], [3, 4]]),
            ones + fours, threes * fours)


def broadcasting():
    rand = torch.rand(2, 4)
    a = torch.ones(4, 3, 2)
    return (rand, rand * (torch.ones(1, 4) * 2), a * torch.rand(3, 2),
            a * torch.rand(3, 1), a * torch.rand(1, 2))


def common_functions():
    a = torch.rand(2, 4) * 2 - 1
    return a, torch.abs(a), torch.ceil(a), torch.floor(a), torch.clamp(a, -0.5, 0.5)


def trigonometry():
    angles = torch.tensor([0, math.pi / 4, math.pi / 2, 3 * math.pi / 4])
    sines = torch.sin(angles)
    return angles, sines, torch.asin(sines)


def logic_and_reductions():
    d = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    return (torch.bitwise_xor(torch.tensor([1, 5, 11]), torch.tensor([2, 7, 10])),
            torch.eq(d, torch.ones(1, 2)), torch.max(d), torch.max(d).item(),
            torch.mean(d), torch.std(d), torch.prod(d),
            torch.unique(torch.tensor([1, 2, 1, 2, 1, 2])))


def vectors_and_matrices():
    v1 = torch.tensor([1.0, 0.0, 0.0])
    v2 = torch.tensor([0.0, 1.0, 0.0])
    m1 = torch.rand(2, 2)
    m3 = torch.matmul(m1, torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    u, s, vh = torch.linalg.svd(m3)
    return torch.linalg.cross(v2, v1), m1, m3, s, (u * s) @ vh


def altering_in_place():
    angles = torch.tensor([0, math.pi / 4, math.pi / 2, 3 * math.pi / 4])
    angles.sin_()
    a = torch.ones(2, 2)
    b = torch.rand(2, 2)
    a.add_(b)
    b.mul_(b)
    return angles, a, b


def writing_into_a_tensor():
    a = torch.rand(2, 2)
    b = torch.rand(2, 2)
    c = torch.zeros(2, 2)
    torch.matmul(a, b, out=c)
    product = c.clone()
    torch.rand(2, 2, out=c)
    return a @ b, product, c


def copying():
    a = torch.ones(2, 2)
    alias = a
    b = a.clone()
    a[0][1] = 561
    return alias, b


def cloning_with_autograd():
    a = torch.rand(2, 2, requires_grad=True)
    return a, a.clone().requires_grad, a.detach().clone().requires_grad


def moving_to_an_accelerator():
    my_device = (torch.accelerator.current_accelerator()
                 if torch.accelerator.is_available() else torch.device("cpu"))
    x = torch.rand(2, 2, device=my_device)
    y = torch.rand(2, 2).to(my_device)
    return (x + y).device.type,


def changing_the_number_of_dimensions():
    a = torch.rand(3, 226, 226)
    c = torch.rand(1, 20)
    d = torch.rand(2, 2)
    e = torch.ones(4, 3, 2) * torch.rand(3).unsqueeze(1)
    batch_me = torch.rand(3, 226, 226)
    batch_me.unsqueeze_(0)
    return (a.unsqueeze(0).shape, c.squeeze(0).shape, d.squeeze(0).shape, e,
            batch_me.shape)


def reshaping():
    output3d = torch.rand(6, 20, 20)
    return output3d.shape, output3d.reshape(6 * 20 * 20).shape


SECTIONS = [creating_tensors, random_tensors_and_seeding, tensor_shapes,
            tensors_from_data, data_types, arithmetic, broadcasting, common_functions,
            trigonometry, logic_and_reductions, vectors_and_matrices,
            altering_in_place, writing_into_a_tensor, copying,
            cloning_with_autograd, moving_to_an_accelerator,
            changing_the_number_of_dimensions, reshaping]


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().double().flatten().tolist()
    if isinstance(value, torch.Size):
        return list(value)
    return value


print(json.dumps({section.__name__.replace("_", "-"): [plain(v) for v in section()]
                  for section in SECTIONS}))
