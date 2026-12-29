import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def displacement(x_0, v_0, t):
    return (x_0 + (v_0 * t))

def kinetic_energy(m_1, v_x):
    return ((0.5 * m_1) * (v_x ** 2))

def f(x_1):
    return (x_1 ** 2)

# === Classes ===
class Particle(nn.Module):
    def __init__(self, m_1, x_0, v_x):
        super().__init__()
        self.m_1 = torch.as_tensor(m_1).float()
        self.x_0 = torch.as_tensor(x_0).float()
        self.v_x = torch.as_tensor(v_x).float()

    def position(self, t):
        this = self
        t = torch.as_tensor(t, device=DEVICE).float()
        return (self.x_0 + (self.v_x * t))

    def energy(self):
        this = self
        return (((0.5 * self.m_1) * self.v_x) * self.v_x)

# === Program ===
x_0 = 1.5
x_1 = 4.0
x_1_2 = 0.25
v_x = 2.0
v_i = 3.0
θ_1 = 0.5
sum_0 = (x_0 + x_1)
product_0 = (v_x * v_i)
print(print(sum_0))
print(print(product_0))
x_t = displacement(0.0, 2.0, 3.0)
print(print(x_t))
e_k = kinetic_energy(2.0, 3.0)
print(print(e_k))
particle_1 = Particle(2.0, 1.0, 3.0).to(DEVICE)
pos_1 = particle_1.position(2.0)
e_k_1 = particle_1.energy()
print(print(pos_1))
print(print(e_k_1))
x_a = torch.tensor(3.0, requires_grad=True)
f_a = f(x_a)
df_a = compute_grad(lambda _dx_a: f(_dx_a), x_a)
print(print(df_a))
x_0_square = (x_0 ** 2.0)
print(print(x_0_square))