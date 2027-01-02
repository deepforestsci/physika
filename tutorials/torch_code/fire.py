import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def max_force(F):
    m = 0.0
    for p in range(int(0), int(len(F))):
        f = torch.sum((F[int(p)] * F[int(p)]) if isinstance((F[int(p)] * F[int(p)]), torch.Tensor) else torch.tensor(float((F[int(p)] * F[int(p)]))))
        if f > m:
            m = f
    return torch.sqrt(m if isinstance(m, torch.Tensor) else torch.tensor(float(m)))

def fire_step(r, v, F, st):
    v0 = (v * 1.0)
    dt = (st[int(0)] * 1.0)
    a = (st[int(1)] * 1.0)
    k = (st[int(2)] * 1.0)
    x = 0.0
    y = 0.0
    if torch.sum((F * v0) if isinstance((F * v0), torch.Tensor) else torch.tensor(float((F * v0)))) > 0.0:
        x = (1.0 - a)
        y = (a * torch.sqrt((torch.sum((v0 * v0) if isinstance((v0 * v0), torch.Tensor) else torch.tensor(float((v0 * v0)))) / torch.sum((F * F) if isinstance((F * F), torch.Tensor) else torch.tensor(float((F * F))))) if isinstance((torch.sum((v0 * v0) if isinstance((v0 * v0), torch.Tensor) else torch.tensor(float((v0 * v0)))) / torch.sum((F * F) if isinstance((F * F), torch.Tensor) else torch.tensor(float((F * F))))), torch.Tensor) else torch.tensor(float((torch.sum((v0 * v0) if isinstance((v0 * v0), torch.Tensor) else torch.tensor(float((v0 * v0)))) / torch.sum((F * F) if isinstance((F * F), torch.Tensor) else torch.tensor(float((F * F)))))))))
        if k > 5.0:
            a = (a * 0.99)
            dt = (dt * 1.1)
            if dt > 1.0:
                dt = 1.0
        k = (k + 1.0)
    else:
        if k > (-0.5):
            a = 0.1
            dt = (dt * 0.5)
        k = 0.0
    u = ((x * v0) + ((y + dt) * F))
    h = (dt * 1.0)
    d = (dt * torch.sqrt(torch.sum((u * u) if isinstance((u * u), torch.Tensor) else torch.tensor(float((u * u)))) if isinstance(torch.sum((u * u) if isinstance((u * u), torch.Tensor) else torch.tensor(float((u * u)))), torch.Tensor) else torch.tensor(float(torch.sum((u * u) if isinstance((u * u), torch.Tensor) else torch.tensor(float((u * u))))))))
    if d > 0.2:
        h = ((dt * 0.2) / d)
    for p in range(int(0), int(len(r))):
        r[int(p)] = (r[int(p)] + (h * u[int(p)]))
        v[int(p)] = u[int(p)]
    st[int(0)] = dt
    st[int(1)] = a
    st[int(2)] = k
    return dt

def lj_energy(r):
    E = 0.0
    for p in range(int(0), int(len(r))):
        for q in range(int(0), int(len(r))):
            if p < q:
                d = (r[int(p)] - r[int(q)])
                s = (1.0 / torch.sum((d * d) if isinstance((d * d), torch.Tensor) else torch.tensor(float((d * d)))))
                E = (E + (4.0 * ((s ** 6.0) - (s ** 3.0))))
    return E

def relax(r, fmax, steps):
    st = torch.stack([torch.as_tensor(0.1), torch.as_tensor(0.1), torch.as_tensor((0.0 - 1.0))])
    v = (0.0 * r)
    taken = 0.0
    for s in range(int(0), int(steps)):
        F = (-compute_grad(lambda _dr: lj_energy(_dr), r))
        if max_force(F) >= fmax:
            fire_step(r, v, F, st)
            taken = (taken + 1.0)
    return taken

# === Program ===
r = torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.65, 1.13, 0.0], [0.65, 0.39, 1.04]], device=DEVICE)
print(lj_energy(r))
print(relax(r, 0.01, 200.0))
print(lj_energy(r))
print(r)