import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def append(u, v, n=None):
    if n is None:
        n = int(u.shape[0])
    return torch.cat([u, torch.stack([torch.as_tensor(v)])])

def f(y, θ):
    return ((-θ) * y)

def solver(θ, y0, timesteps, Δt):
    y_array = torch.stack([torch.as_tensor(y0)])
    y = y0
    for i in range(int(0), int(timesteps)):
        dy = f(y, θ)
        y = y + (Δt * dy)
        y_array = append(y_array, y)
    return y_array

def calculate_loss(θ, y0, timesteps, Δt):
    y_predicted = solver(θ, y0, timesteps, Δt)
    L = 0.0
    for i in range(int(0), int((timesteps + 1))):
        L = L + ((y_predicted[int(i)] - y_true[int(i)]) ** 2)
    return ((L / timesteps) + 1)

# === Program ===
timesteps = 10
Δt, y0 = 0.1, 1.0
true_θ = 2.0
y_true = solver(true_θ, y0, timesteps, Δt)
θ = torch.tensor(1.0, requires_grad=True)
lr = 0.1
epochs = 1
for i in range(int(0), int(epochs)):
    l = calculate_loss(θ, y0, timesteps, Δt)
    g = compute_grad(l, θ)
    θ = (θ - (lr * g))
y_predicted = solver(θ, y0, timesteps, Δt)