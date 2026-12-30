import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def laplacian(u, dx):
    s = (((torch.roll(u, 1, 0) + torch.roll(u, (-1), 0)) + torch.roll(u, 1, 1)) + torch.roll(u, (-1), 1))
    return ((s - (4.0 * u)) / (dx ** 2))

def undercooling_drive(T, Te, α, γ, π):
    one = ((0.0 * T) + 1.0)
    angle = torch.atan2((γ * (Te - T)), one)
    return ((α / π) * angle)

def anisotropic_flux(px, py, ε_bar, δ):
    px2 = (px * px)
    py2 = (py * py)
    r4 = (((px2 + py2) ** 2) + 1e-12)
    cos4 = ((((px2 ** 2) - ((6.0 * px2) * py2)) + (py2 ** 2)) / r4)
    sin4 = ((((4.0 * px) * py) * (px2 - py2)) / r4)
    ε = (ε_bar * (1.0 + (δ * cos4)))
    dε = ((((-4.0) * ε_bar) * δ) * sin4)
    Jx = (((ε ** 2) * px) - ((ε * dε) * py))
    Jy = (((ε ** 2) * py) + ((ε * dε) * px))
    return torch.stack([torch.as_tensor(Jx), torch.as_tensor(Jy)])

def initial_state(Nx, dx, r0, w0):
    center = ((0.5 * Nx) * dx)
    x = torch.stack([((k + 0.5) * dx) for _fi_k in range(int(Nx)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
    dx_sq = ((x - center) ** 2)
    p0 = torch.stack([(1.0 / (1.0 + torch.exp(((torch.sqrt((dx_sq[int(k)] + dx_sq) if isinstance((dx_sq[int(k)] + dx_sq), torch.Tensor) else torch.tensor(float((dx_sq[int(k)] + dx_sq)))) - r0) / w0) if isinstance(((torch.sqrt((dx_sq[int(k)] + dx_sq) if isinstance((dx_sq[int(k)] + dx_sq), torch.Tensor) else torch.tensor(float((dx_sq[int(k)] + dx_sq)))) - r0) / w0), torch.Tensor) else torch.tensor(float(((torch.sqrt((dx_sq[int(k)] + dx_sq) if isinstance((dx_sq[int(k)] + dx_sq), torch.Tensor) else torch.tensor(float((dx_sq[int(k)] + dx_sq)))) - r0) / w0)))))) for _fi_k in range(int(Nx)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
    T0 = (0.0 * p0)
    return torch.stack([torch.as_tensor(p0), torch.as_tensor(T0)])

def kobayashi_step(state, χ, δ, K, noise_amp):
    p = state[int(0)]
    T = state[int(1)]
    p_xp = torch.roll(p, (-1), 0)
    p_xm = torch.roll(p, 1, 0)
    p_yp = torch.roll(p, (-1), 1)
    p_ym = torch.roll(p, 1, 1)
    dpx_c = ((p_xp - p_xm) / (2.0 * dx))
    dpy_c = ((p_yp - p_ym) / (2.0 * dx))
    px_xf = ((p_xp - p) / dx)
    py_xf = (0.5 * (dpy_c + torch.roll(dpy_c, (-1), 0)))
    px_yf = (0.5 * (dpx_c + torch.roll(dpx_c, (-1), 1)))
    py_yf = ((p_yp - p) / dx)
    flux_xf = anisotropic_flux(px_xf, py_xf, ε_bar, δ)
    flux_yf = anisotropic_flux(px_yf, py_yf, ε_bar, δ)
    Jx = flux_xf[int(0)]
    Jy = flux_yf[int(1)]
    div_J = ((((Jx - torch.roll(Jx, 1, 0)) + Jy) - torch.roll(Jy, 1, 1)) / dx)
    drive = (undercooling_drive(T, Te, α, γ, π) + (noise_amp * χ))
    reaction = ((p * (1.0 - p)) * ((p - 0.5) + drive))
    dp = ((dt / τ) * (div_J + reaction))
    next_p = (p + dp)
    next_T = ((T + (dt * laplacian(T, dx))) + (K * dp))
    return torch.stack([torch.as_tensor(next_p), torch.as_tensor(next_T)])

def solver(ic, χ, δ, K, noise_amp, steps):
    state = ic
    for s in range(int(0), int(steps)):
        state = kobayashi_step(state, χ, δ, K, noise_amp)
    return state

def calculate_loss(δ):
    pred = solver(ic_inv, χ_inv, δ, K, 0.0, steps_inv)
    loss = torch.mean(((pred - true_state) ** 2) if isinstance(((pred - true_state) ** 2), torch.Tensor) else torch.tensor(float(((pred - true_state) ** 2))))
    return loss

# === Program ===
dx = 0.025
dt = 0.00012
τ = 0.0003
ε_bar = 0.01
K = 1.6
Te = 1.0
α = 0.9
γ = 10.0
π = 3.141592653589793
noise_amp = 0.08
r0 = 0.08
w0 = (1.4142135623730951 * ε_bar)
Nx_fwd = 220
steps_fwd = 1500
true_δ = 0.05
ic_fwd = initial_state(Nx_fwd, dx, r0, w0)
χ_fwd = torch.stack([torch.distributions.Uniform((-0.5), 0.5).rsample((int(Nx_fwd),)) for _fi_k in range(int(Nx_fwd)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
dendrite = solver(ic_fwd, χ_fwd, true_δ, K, noise_amp, steps_fwd)
enthalpy_drift = torch.mean(((dendrite[int(1)] - (K * dendrite[int(0)])) - (ic_fwd[int(1)] - (K * ic_fwd[int(0)]))) if isinstance(((dendrite[int(1)] - (K * dendrite[int(0)])) - (ic_fwd[int(1)] - (K * ic_fwd[int(0)]))), torch.Tensor) else torch.tensor(float(((dendrite[int(1)] - (K * dendrite[int(0)])) - (ic_fwd[int(1)] - (K * ic_fwd[int(0)]))))))
print(enthalpy_drift)
Nx_inv = 64
steps_inv = 300
ic_inv = initial_state(Nx_inv, dx, r0, w0)
χ_inv = torch.zeros(int(Nx_inv), int(Nx_inv), device=DEVICE)
true_state = solver(ic_inv, χ_inv, true_δ, K, 0.0, steps_inv)
δ = torch.tensor(0.01, requires_grad=True)
learning_rate = 0.035
epochs = 1
for epoch in range(int(0), int(epochs)):
    g = compute_grad(lambda _dδ: calculate_loss(_dδ), δ)
    δ = (δ - (learning_rate * g))
    print(δ)