import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def grow(x):
    v = x
    running_1 = 1.0
    for k_1 in range(int(0), int(1000)):
        if running_1 > 0.0:
            if v < 10.0:
                v = (v * 2.0)
                if v > 7.0:
                    running_1 = 0.0
                if running_1 != 0.0:
                    v = (v + 1.0)
            else:
                running_1 = 0.0
    return v

# === Program ===
print(torch.full((int(2), int(3), ), 0.0, device=DEVICE))
n = 0.0
running_2 = 1.0
for k_4 in range(int(0), int(1000)):
    if running_2 > 0.0:
        if n < 100.0:
            n = (n + 1.0)
            if (n * n) > 50.0:
                running_2 = 0.0
        else:
            running_2 = 0.0
x1 = torch.tensor(1.5, requires_grad=True)
y = x1
running_3 = 1.0
for k_5 in range(int(0), int(1000)):
    if running_3 > 0.0:
        if y < 10.0:
            y = (y * 2.0)
        else:
            running_3 = 0.0
print(compute_grad(y, x1))
print(compute_grad(lambda _dx1: grow(_dx1), x1))
p = torch.tensor([1, 2, 3], device=DEVICE)
q = torch.tensor([4, 5, 6], device=DEVICE)
d = torch.sum(torch.stack([(p[int(i)] * q[int(i)]) for _fi_i in range(int(len(p))) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]) if isinstance(torch.stack([(p[int(i)] * q[int(i)]) for _fi_i in range(int(len(p))) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(p[int(i)] * q[int(i)]) for _fi_i in range(int(len(p))) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]))))
print(d)