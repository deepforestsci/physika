import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def rk4_step(f, x, dt):
    k1 = f(x)
    k2 = f((x + ((0.5 * dt) * k1)))
    k3 = f((x + ((0.5 * dt) * k2)))
    k4 = f((x + (dt * k3)))
    return (x + ((dt / 6.0) * (((k1 + (2.0 * k2)) + (2.0 * k3)) + k4)))

def rk4_solve(f, x0, dt, n):
    x = x0
    for k in range(int(0), int(n)):
        x = rk4_step(f, x, dt)
    return x

def pendulum(x):
    return torch.stack([torch.as_tensor(x[int(1)]), torch.as_tensor((0.0 - (9.81 * torch.sin(x[int(0)] if isinstance(x[int(0)], torch.Tensor) else torch.tensor(float(x[int(0)]))))))])

def decay(x):
    return (0.0 - (0.5 * x))

def lotka_volterra(x):
    return torch.stack([torch.as_tensor(((1.1 * x[int(0)]) - ((0.4 * x[int(0)]) * x[int(1)]))), torch.as_tensor((((0.1 * x[int(0)]) * x[int(1)]) - (0.4 * x[int(1)])))])

# === Program ===
dt = 0.01
print(rk4_step(pendulum, torch.tensor([0.5, 0.0], device=DEVICE), dt))
print(rk4_step(decay, torch.tensor([1.0, 2.0, 3.0], device=DEVICE), dt))
print(rk4_solve(pendulum, torch.tensor([0.5, 0.0], device=DEVICE), dt, 100))
print(rk4_solve(decay, torch.tensor([1.0, 2.0, 3.0], device=DEVICE), dt, 200))
print(rk4_solve(lotka_volterra, torch.tensor([10.0, 5.0], device=DEVICE), dt, 500))