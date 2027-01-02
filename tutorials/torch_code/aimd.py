import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def twoK(p, m, nat):
    return torch.sum(torch.stack([(torch.sum((p[int(q)] * p[int(q)]) if isinstance((p[int(q)] * p[int(q)]), torch.Tensor) else torch.tensor(float((p[int(q)] * p[int(q)])))) / m[int(q)]) for _fi_q in range(int(nat)) for q in [torch.tensor(float(_fi_q), device=DEVICE)]]) if isinstance(torch.stack([(torch.sum((p[int(q)] * p[int(q)]) if isinstance((p[int(q)] * p[int(q)]), torch.Tensor) else torch.tensor(float((p[int(q)] * p[int(q)])))) / m[int(q)]) for _fi_q in range(int(nat)) for q in [torch.tensor(float(_fi_q), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(torch.sum((p[int(q)] * p[int(q)]) if isinstance((p[int(q)] * p[int(q)]), torch.Tensor) else torch.tensor(float((p[int(q)] * p[int(q)])))) / m[int(q)]) for _fi_q in range(int(nat)) for q in [torch.tensor(float(_fi_q), device=DEVICE)]]))))

def kinetic(p, m, nat, z=None):
    if z is None:
        z = int(p.shape[0])
    return (0.5 * twoK(p, m, nat))

def temperature(p, m, nat, Nf, z=None):
    if z is None:
        z = int(p.shape[0])
    return (twoK(p, m, nat) / (Nf * 8.617330337217213e-05))

def Q_chain(Nf, kT, τ, M):
    Q = torch.zeros(int(M), device=DEVICE)
    for j in range(int(0), int(M)):
        Q[int(j)] = ((kT * τ) * τ)
    Q[int(0)] = (((Nf * kT) * τ) * τ)
    return Q

def S2_link(pη, j, K2, Q, kT, Nf, M, δ2, δ4):
    out = (pη * 1.0)
    e4 = 1.0
    if j < (M - 1.0):
        e4 = torch.exp((((-δ4) * pη[int((j + 1))]) / Q[int((j + 1))]) if isinstance((((-δ4) * pη[int((j + 1))]) / Q[int((j + 1))]), torch.Tensor) else torch.tensor(float((((-δ4) * pη[int((j + 1))]) / Q[int((j + 1))]))))
    G = (K2 - (Nf * kT))
    if j > 0.0:
        G = (((pη[int((j - 1))] * pη[int((j - 1))]) / Q[int((j - 1))]) - kT)
    out[int(j)] = (((pη[int(j)] * e4) + (δ2 * G)) * e4)
    return out

def S2_down(pη0, p, m, Q, kT, Nf, nat, M, δ2, δ4):
    K2 = twoK(p, m, nat)
    pη = pη0
    for b in range(int(0), int(M)):
        pη = S2_link(pη, ((M - 1.0) - b), K2, Q, kT, Nf, M, δ2, δ4)
    return pη

def S2_up(pη0, p, m, Q, kT, Nf, nat, M, δ2, δ4):
    K2 = twoK(p, m, nat)
    pη = pη0
    for b in range(int(0), int(M)):
        pη = S2_link(pη, b, K2, Q, kT, Nf, M, δ2, δ4)
    return pη

def nhc_energy(η, pη, Q, kT, Nf, M):
    chain = torch.sum(torch.stack([(((0.5 * pη[int(j)]) * pη[int(j)]) / Q[int(j)]) for _fi_j in range(int(M)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(((0.5 * pη[int(j)]) * pη[int(j)]) / Q[int(j)]) for _fi_j in range(int(M)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(((0.5 * pη[int(j)]) * pη[int(j)]) / Q[int(j)]) for _fi_j in range(int(M)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]))))
    return ((chain + ((Nf * kT) * η[int(0)])) + (kT * torch.sum(η[int(1):] if isinstance(η[int(1):], torch.Tensor) else torch.tensor(float(η[int(1):])))))

def sy_deltas(delta, L, ndiv):
    δs = torch.zeros(int(L), device=DEVICE)
    for b in range(int(0), int((L / 3.0))):
        δs[int((3 * b))] = ((1.3512071919596578 * delta) / ndiv)
        δs[int(((3 * b) + 1))] = (((-1.7024143839193153) * delta) / ndiv)
        δs[int(((3 * b) + 2))] = ((1.3512071919596578 * delta) / ndiv)
    return δs

def maxwell_boltzmann(ξ, m, free, T):
    ξ = ξ.to(DEVICE)
    p = (ξ * 1.0)
    for b in range(int(0), int(len(m))):
        p[int(b)] = ((free[int(b)] * torch.sqrt(((m[int(b)] * 8.617330337217213e-05) * T) if isinstance(((m[int(b)] * 8.617330337217213e-05) * T), torch.Tensor) else torch.tensor(float(((m[int(b)] * 8.617330337217213e-05) * T))))) * ξ[int(b)])
    old = kinetic(p, m, len(m))
    v = (0.0 * p[int(0)])
    for b in range(int(0), int(len(m))):
        v = (v + (p[int(b)] / torch.sum(m if isinstance(m, torch.Tensor) else torch.tensor(float(m)))))
    for b in range(int(0), int(len(m))):
        p[int(b)] = (p[int(b)] - ((free[int(b)] * m[int(b)]) * v))
    return (p * torch.sqrt((old / kinetic(p, m, len(m))) if isinstance((old / kinetic(p, m, len(m))), torch.Tensor) else torch.tensor(float((old / kinetic(p, m, len(m)))))))

def integrate_nhc(p, pη, η, m, Q, kT, δs):
    n = len(m)
    for a in range(int(0), int(len(δs))):
        δ = δs[int(a)]
        x = S2_down(pη, p, m, Q, kT, (3.0 * n), n, 3.0, (δ / 2.0), (δ / 4.0))
        for b in range(int(0), int(n)):
            p[int(b)] = (p[int(b)] * torch.exp((((-δ) * x[int(0)]) / Q[int(0)]) if isinstance((((-δ) * x[int(0)]) / Q[int(0)]), torch.Tensor) else torch.tensor(float((((-δ) * x[int(0)]) / Q[int(0)])))))
        y = S2_up(x, p, m, Q, kT, (3.0 * n), n, 3.0, (δ / 2.0), (δ / 4.0))
        for j in range(int(0), int(3)):
            η[int(j)] = (η[int(j)] + ((δ * x[int(j)]) / Q[int(j)]))
            pη[int(j)] = y[int(j)]
    return 0.0

def run_md(r, p, m, T, dt, steps):
    n = len(m)
    h = (dt * 0.09822694788464063)
    kT = (8.617330337217213e-05 * T)
    Q = Q_chain((3.0 * n), kT, (50.0 * 0.09822694788464063), 3.0)
    δs = sy_deltas((h / 2.0), 6.0, 2.0)
    pη = torch.zeros(int(3), device=DEVICE)
    η = torch.zeros(int(3), device=DEVICE)
    log = torch.zeros(int((steps + 1)), int(4), device=DEVICE)
    F = (0.0 * r)
    for s in range(int(0), int((steps + 1))):
        if s > 0:
            integrate_nhc(p, pη, η, m, Q, kT, δs)
            for b in range(int(0), int(n)):
                p[int(b)] = (p[int(b)] + ((h / 2.0) * F[int(b)]))
                r[int(b)] = (r[int(b)] + ((h * p[int(b)]) / m[int(b)]))
        x = detach_grad((r * 1.0))
        e = lj_energy(x)
        F = (-detach(compute_grad(e, x)))
        if s > 0:
            for b in range(int(0), int(n)):
                p[int(b)] = (p[int(b)] + ((h / 2.0) * F[int(b)]))
            integrate_nhc(p, pη, η, m, Q, kT, δs)
        log[int(s), int(0)] = detach(e)
        log[int(s), int(1)] = kinetic(p, m, n)
        log[int(s), int(2)] = ((log[int(s), int(0)] + log[int(s), int(1)]) + nhc_energy(η, pη, Q, kT, (3.0 * n), 3.0))
        log[int(s), int(3)] = temperature(p, m, n, (3.0 * n))
    return log

def lj_energy(r):
    E = 0.0
    for p in range(int(0), int(len(r))):
        for q in range(int(0), int(len(r))):
            if p < q:
                d = (r[int(p)] - r[int(q)])
                s = (1.0 / torch.sum((d * d) if isinstance((d * d), torch.Tensor) else torch.tensor(float((d * d)))))
                E = (E + (4.0 * ((s ** 6.0) - (s ** 3.0))))
    return E

# === Program ===
r = torch.tensor([[0.0, 0.0, 0.9165], [0.6481, 0.0, 0.0], [(-0.324), 0.5612, 0.0], [(-0.324), (-0.5612), 0.0]], device=DEVICE)
m = torch.tensor([28.085, 28.085, 28.085, 28.085], device=DEVICE)
free = torch.tensor([1.0, 1.0, 1.0, 1.0], device=DEVICE)
torch.manual_seed(int(1))
ξ = torch.distributions.Normal(0.0, 1.0).rsample((int(4), int(3),))
p = maxwell_boltzmann(ξ, m, free, 300.0)
log = run_md(r, p, m, 300.0, 1.0, 100.0)
print(log[int(0)])
print(log[int(100)])
print((max(log[:, int(2)]) - min(log[:, int(2)])))