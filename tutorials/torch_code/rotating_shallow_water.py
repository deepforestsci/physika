import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def face_speed(a, axis):
    neighbor = torch.roll(a, (-1), axis)
    return (0.5 * ((a + neighbor) + torch.abs((a - neighbor) if isinstance((a - neighbor), torch.Tensor) else torch.tensor(float((a - neighbor))))))

def divergence(w, fx, fy, ax, ay, dx, dy):
    F = ((0.5 * (fx + torch.roll(fx, (-1), 0))) - ((0.5 * ax) * (torch.roll(w, (-1), 0) - w)))
    G = ((0.5 * (fy + torch.roll(fy, (-1), 1))) - ((0.5 * ay) * (torch.roll(w, (-1), 1) - w)))
    return (((-(F - torch.roll(F, 1, 0))) / dx) - ((G - torch.roll(G, 1, 1)) / dy))

def rhs(q, g, f, dx, dy):
    h, hu, hv = q[int(0)], q[int(1)], q[int(2)]
    u, v = (hu / h), (hv / h)
    c = torch.sqrt((g * h) if isinstance((g * h), torch.Tensor) else torch.tensor(float((g * h))))
    ax = face_speed((torch.abs(u if isinstance(u, torch.Tensor) else torch.tensor(float(u))) + c), 0)
    ay = face_speed((torch.abs(v if isinstance(v, torch.Tensor) else torch.tensor(float(v))) + c), 1)
    pressure = (((0.5 * g) * h) * h)
    Fx_h, Fx_hu, Fx_hv = hu, ((hu * u) + pressure), (hu * v)
    Fy_h, Fy_hu, Fy_hv = hv, (hv * u), ((hv * v) + pressure)
    dh = divergence(h, Fx_h, Fy_h, ax, ay, dx, dy)
    dhu = (divergence(hu, Fx_hu, Fy_hu, ax, ay, dx, dy) + (f * hv))
    dhv = (divergence(hv, Fx_hv, Fy_hv, ax, ay, dx, dy) - (f * hu))
    return torch.stack([torch.as_tensor(dh), torch.as_tensor(dhu), torch.as_tensor(dhv)])

def rk3_step(q, g, f, dx, dy, Δt):
    q1 = (q + (Δt * rhs(q, g, f, dx, dy)))
    q2 = ((0.75 * q) + (0.25 * (q1 + (Δt * rhs(q1, g, f, dx, dy)))))
    q_next = ((q / 3.0) + ((2.0 / 3.0) * (q2 + (Δt * rhs(q2, g, f, dx, dy)))))
    return q_next

def initial_state(Nx, Ny, H, amplitude):
    x = torch.stack([((i + 0.5) / Nx) for _fi_i in range(int(Nx)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    y = torch.stack([((j + 0.5) / Ny) for _fi_j in range(int(Ny)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
    π = 3.141592653589793
    bump = torch.stack([torch.stack([torch.exp((((torch.cos(((2 * π) * (x[int(i)] - 0.5)) if isinstance(((2 * π) * (x[int(i)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (x[int(i)] - 0.5))))) + torch.cos(((2 * π) * (y[int(j)] - 0.5)) if isinstance(((2 * π) * (y[int(j)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (y[int(j)] - 0.5)))))) - 2.0) / 0.12) if isinstance((((torch.cos(((2 * π) * (x[int(i)] - 0.5)) if isinstance(((2 * π) * (x[int(i)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (x[int(i)] - 0.5))))) + torch.cos(((2 * π) * (y[int(j)] - 0.5)) if isinstance(((2 * π) * (y[int(j)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (y[int(j)] - 0.5)))))) - 2.0) / 0.12), torch.Tensor) else torch.tensor(float((((torch.cos(((2 * π) * (x[int(i)] - 0.5)) if isinstance(((2 * π) * (x[int(i)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (x[int(i)] - 0.5))))) + torch.cos(((2 * π) * (y[int(j)] - 0.5)) if isinstance(((2 * π) * (y[int(j)] - 0.5)), torch.Tensor) else torch.tensor(float(((2 * π) * (y[int(j)] - 0.5)))))) - 2.0) / 0.12)))) for _fi_j in range(int(Ny)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) for _fi_i in range(int(Nx)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    h = (H + (amplitude * bump))
    zero = (0.0 * h)
    return torch.stack([torch.as_tensor(h), torch.as_tensor(zero), torch.as_tensor(zero)])

def fit_velocity(candidate_f):
    q = fit_initial
    for k in range(int(0), int(fit_steps)):
        q = rk3_step(q, g, candidate_f, fit_dx, fit_dx, Δt)
    return torch.stack([torch.as_tensor((q[int(1)] / q[int(0)])), torch.as_tensor((q[int(2)] / q[int(0)]))])

def fit_loss(candidate_f):
    predicted = fit_velocity(candidate_f)
    return (torch.mean(((predicted - observed) ** 2) if isinstance(((predicted - observed) ** 2), torch.Tensor) else torch.tensor(float(((predicted - observed) ** 2)))) / torch.mean((observed ** 2) if isinstance((observed ** 2), torch.Tensor) else torch.tensor(float((observed ** 2)))))

# === Program ===
Nx = 24
Ny = 24
H, g, f = 1.0, 1.0, 5.0
dx, dy = (1.0 / Nx), (1.0 / Ny)
Δt = 0.003
steps = 200
initial = initial_state(Nx, Ny, H, 0.05)
final = initial
for step in range(int(0), int(steps)):
    final = rk3_step(final, g, f, dx, dy, Δt)
mean_depth_change = torch.mean((final[int(0)] - initial[int(0)]) if isinstance((final[int(0)] - initial[int(0)]), torch.Tensor) else torch.tensor(float((final[int(0)] - initial[int(0)]))))
print(mean_depth_change)
fit_N = 12
fit_steps = 40
fit_dx = (1.0 / fit_N)
fit_initial = initial_state(fit_N, fit_N, H, 0.05)
true_f = 5.0
observed = fit_velocity(true_f)
learned_f, learning_rate = 2.0, 100.0
epochs = 8
initial_loss = fit_loss(learned_f)
for epoch in range(int(0), int(epochs)):
    dJ_df = compute_grad(fit_loss, learned_f)
    learned_f = (learned_f - (learning_rate * dJ_df))
final_loss = fit_loss(learned_f)
print(true_f)
print(initial_loss)
print(learned_f)
print(final_loss)