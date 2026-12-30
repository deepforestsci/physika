import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def sign(v):
    s = 0.0
    if v > 0.0:
        s = 1.0
    if v < 0.0:
        s = (-1.0)
    return s

def accel(δ, v, σ, T, k, c, μ, β, M):
    return ((((((k * δ) - (c * v)) - (μ * σ)) - (((β * σ) * v) * v)) + ((T * ((σ * σ) + σ)) / 2.0)) / M)

def step(y, v, T, q):
    δ = (L0 - y)
    a = (-g)
    if δ > 0.0:
        σ = sign(v)
        a = (a + accel(δ, v, σ, T, q[int(0)], q[int(1)], q[int(2)], q[int(3)], 1.0))
    w = (v + (dt * a))
    return torch.stack([torch.as_tensor((y + (dt * w))), torch.as_tensor(w)])

def real_step(y, v, T):
    for j in range(int(0), int(4)):
        δ = (L0 - y)
        a = (-g)
        if δ > 0.0:
            σ = sign(v)
            a = (((((a + (400.0 * δ)) - v) - ((30.0 * δ) * σ)) - (((0.3 * σ) * v) * v)) + ((T * ((σ * σ) + σ)) / 2.0))
        v = (v + ((0.25 * dt) * a))
        y = (y + ((0.25 * dt) * v))
    return torch.stack([torch.as_tensor(y), torch.as_tensor(v)])

def hop(T, who, q, n):
    y = 0.55
    v = 0.0
    s = torch.stack([torch.as_tensor(y), torch.as_tensor(v)])
    h = torch.zeros(int(n), device=DEVICE)
    for i in range(int(0), int(n)):
        if who > 0.5:
            s = real_step(y, v, T)
        else:
            s = step(y, v, T, q)
        y = s[int(0)]
        v = s[int(1)]
        h[int(i)] = y
    return h

def apex(T, who, q):
    h = hop(T, who, q, 750)
    top = max(h[int(450):])
    return top

def miss(T, q, data):
    d = (hop(T, SIM, q, 450) - data)
    return (torch.sum((d * d) if isinstance((d * d), torch.Tensor) else torch.tensor(float((d * d)))) / 450.0)

def phys(w):
    return torch.stack([torch.as_tensor((100.0 * w[int(0)])), torch.as_tensor(w[int(1)]), torch.as_tensor(((4.0 * w[int(2)]) * w[int(2)])), torch.as_tensor((w[int(3)] * w[int(3)]))])

def lossf(w, y_drop, y_hop):
    q = phys(w)
    return (miss(0.0, q, y_drop) + miss(12.0, q, y_hop))

def design(who, q):
    lo = 0.0
    hi = 40.0
    for it in range(int(0), int(12)):
        mid = (0.5 * (lo + hi))
        if apex(mid, who, q) < 0.6:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi))

def fit(start, epochs):
    w = start
    η = torch.tensor([40.0, 40.0, 4.0, 4.0], device=DEVICE)
    for it in range(int(0), int(epochs)):
        grad = compute_grad(lambda _dw: lossf(_dw, y_drop, y_hop), w)
        w = (w - (η * grad))
    return w

def diagnose(l0, l1, l2, floor):
    dec = 0.0
    if l0 > (1.8 * floor):
        if l1 < (0.6 * l0):
            dec = 1.0
        if l2 < (0.6 * l0):
            if l2 < l1:
                dec = 2.0
    return dec

def best(d, w_none, w_fric, w_drag):
    r = w_none
    if d > 0.5:
        r = w_fric
    if d > 1.5:
        r = w_drag
    return r

def heldout(T):
    top = apex(T, REAL, plain)
    return torch.stack([torch.as_tensor((apex(T, SIM, plain) - top)), torch.as_tensor((apex(T, SIM, fitonly) - top)), torch.as_tensor((apex(T, SIM, ours) - top))])

# === Program ===
torch.manual_seed(int(0))
g = 9.81
L0 = 0.3
dt = 0.004
SIM = 0.0
REAL = 1.0
noise_drop = torch.distributions.Normal(0.0, 0.003).rsample((int(450),))
noise_hop = torch.distributions.Normal(0.0, 0.003).rsample((int(450),))
plain = torch.tensor([400.0, 1.0, 0.0, 0.0], device=DEVICE)
y_drop = (hop(0.0, REAL, plain, 450) + noise_drop)
y_hop = (hop(12.0, REAL, plain, 450) + noise_hop)
w_none = fit(torch.tensor([4.0, 1.0, 0.0, 0.0], device=DEVICE), 300)
w_fric = fit(torch.tensor([4.0, 1.0, 0.3, 0.0], device=DEVICE), 300)
w_drag = fit(torch.tensor([4.0, 1.0, 0.0, 0.3], device=DEVICE), 300)
l0 = lossf(w_none, y_drop, y_hop)
l1 = lossf(w_fric, y_drop, y_hop)
l2 = lossf(w_drag, y_drop, y_hop)
print(print(torch.stack([torch.as_tensor(l0), torch.as_tensor(l1), torch.as_tensor(l2)])))
dec = diagnose(l0, l1, l2, ((2.0 * 0.003) * 0.003))
print(print(dec))
wb = best(dec, w_none, w_fric, w_drag)
ours = phys(wb)
fitonly = phys(w_none)
print(print(design(SIM, plain)))
print(print(design(REAL, plain)))
print(print(apex(design(SIM, plain), REAL, plain)))
print(print(apex(design(SIM, fitonly), REAL, plain)))
print(print(apex(design(SIM, ours), REAL, plain)))
print(print(heldout(8.0)))
print(print(heldout(16.0)))
print(print(heldout(25.0)))