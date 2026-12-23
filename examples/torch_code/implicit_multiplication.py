import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def simple_multiply(x, y):
    return (x * y)

def assign_multiply(x, y):
    result = ((2 * x) * y)
    return result

def fx(x):
    return (x * x)

def quadratic(x, a, b, c):
    return ((((a * (x ** 2)) + b) * x) + c)

def wave(x, t, A, k, ω):
    return (A * torch.sin((((k * x) - ω) * t) if isinstance((((k * x) - ω) * t), torch.Tensor) else torch.tensor(float((((k * x) - ω) * t)))))

def gravitational(m1, m2, r, G):
    return (((-G) * m1) * (m2 / r))

# === Classes ===
class A(nn.Module):
    def __init__(self, x, y):
        super().__init__()
        self.x = torch.as_tensor(x).float()
        self.y = torch.as_tensor(y).float()

    def f(self):
        this = self
        return (self.x * self.y)

# === Program ===
x, y, z = 1, 2, 3
mul_xy = (x * y)
mul_xyz = ((x * y) * z)
mul_scalar = (2 * y)
mul_grouped = (2 * (x + y))
print(print(mul_xy))
print(print(mul_xyz))
print(print(mul_scalar))
print(print(mul_grouped))
simple_multiply_result = simple_multiply(x, y)
assign_multiply_result = assign_multiply(x, y)
print(print(simple_multiply_result))
print(print(assign_multiply_result))
a = A(x, y).to(DEVICE)
class_results = a.f()
print(print(class_results))
grad_results = compute_grad(fx, 2)
print(print(grad_results))
quadratic_results = quadratic(2.0, 3.0, 2.0, 1.0)
print(print(quadratic_results))
wave_results = wave(0.5, 0.25, 2.0, 2.0, 4.0)
print(print(wave_results))
gravitational_results = gravitational(5.972e+24, 1.0, 6371000.0, 6.6743e-11)
print(print(gravitational_results))