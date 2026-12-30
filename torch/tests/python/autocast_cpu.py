"""torch.autocast on the CPU in bfloat16: a matmul's dtype and values, a
Linear's forward under the cast with float32 gradients outside it, and
the state before and after the extent.
"""
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
a = torch.randn(3, 4)
b = torch.randn(4, 2)
before = torch.is_autocast_enabled("cpu")
with torch.autocast("cpu", dtype=torch.bfloat16):
    inside = torch.is_autocast_enabled("cpu")
    prod = a @ b
after = torch.is_autocast_enabled("cpu")

torch.manual_seed(1)
lin = nn.Linear(4, 2)
x = torch.randn(8, 4)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = lin(x)
    loss = (y * y).mean()
loss.backward()

half = torch.ones(2, 3, dtype=torch.bfloat16)
classes = torch.tensor([0, 2])
with torch.autocast("cpu", dtype=torch.bfloat16):
    losses = {
        "mse-loss": F.mse_loss(half, half),
        "l1-loss": F.l1_loss(half, half),
        "smooth-l1-loss": F.smooth_l1_loss(half, half),
        "huber-loss": F.huber_loss(half, half),
        "kl-div": F.kl_div(half, half, reduction="sum"),
        "binary-cross-entropy": F.binary_cross_entropy(half, half),
        "binary-cross-entropy-with-logits":
            F.binary_cross_entropy_with_logits(half, half),
        "cross-entropy": F.cross_entropy(half, classes),
        "nll-loss": F.nll_loss(half, classes),
    }
print(json.dumps({
    "before": before,
    "inside": inside,
    "after": after,
    "prod_dtype": str(prod.dtype),
    "prod_values": prod.to(torch.float32).flatten().tolist(),
    "y_dtype": str(y.dtype),
    "loss": float(loss),
    "loss_dtypes": {k: str(v.dtype).removeprefix("torch.")
                    for k, v in losses.items()},
    "grad_dtype": str(lin.weight.grad.dtype),
    "grad_values": lin.weight.grad.flatten().tolist(),
}))
