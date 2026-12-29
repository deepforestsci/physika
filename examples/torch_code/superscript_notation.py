import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def kinetic_energy(m, v):
    return ((0.5 * m) * (v ** 2.0))

def f(x):
    return (x ** 2.0)

# === Classes ===
class Rectangle(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.length = torch.as_tensor(length).float()
        self.width = torch.as_tensor(width).float()

    def diagonal(self):
        this = self
        return torch.sqrt(((self.length ** 2.0) + (self.width ** 2.0)) if isinstance(((self.length ** 2.0) + (self.width ** 2.0)), torch.Tensor) else torch.tensor(float(((self.length ** 2.0) + (self.width ** 2.0)))))

# === Program ===
r, n = 2.0, 3.0
square_r = (r ** 2.0)
cube_r = (r ** 3)
fourth_r = (r ** 4)
print(print(square_r))
print(print(cube_r))
print(print(fourth_r))
power_n = (r ** n)
next_power = (r ** (n + 1))
previous_power = (r ** (n - 1))
print(print(power_n))
print(print(next_power))
print(print(previous_power))
r_2_2 = (r ** 2.2)
print(print(r_2_2))
m, v = 1.0, 1.0
ki = kinetic_energy(m, v)
print(print(ki))
rectangle = Rectangle(3.0, 4.0).to(DEVICE)
rectangle_diagonal = rectangle.diagonal()
print(print(rectangle_diagonal))
grad_value = compute_grad(f, 2.0)
print(print(grad_value))