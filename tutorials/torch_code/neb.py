import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def band_force(F):
    f = 0.0
    for b in range(int(0), int(len(F))):
        g = max_force(F[int(b)])
        if g > f:
            f = g
    return f

def neb_forces(r, F, E, old):
    m = len(E)
    top = 1.0
    q = (r * 1.0)
    G = (F * 1.0)
    for b in range(int(0), int((m - 2))):
        if E[int((b + 1))] >= E[int(top)]:
            top = (b + 1.0)
    for b in range(int(0), int((m - 2))):
        j = (b + 1)
        t1 = (q[int(j)] - q[int((j - 1))])
        t2 = (q[int((j + 1))] - q[int(j)])
        up = (E[int((j + 1))] - E[int(j)])
        dn = (E[int(j)] - E[int((j - 1))])
        c1 = 1.0
        c2 = 1.0
        if old > 0.5:
            if j < top:
                c1 = 0.0
            if j > top:
                c2 = 0.0
        else:
            if (up * dn) > 0.0:
                if up > 0.0:
                    c1 = 0.0
                else:
                    c2 = 0.0
            else:
                c1 = torch.abs(dn if isinstance(dn, torch.Tensor) else torch.tensor(float(dn)))
                c2 = torch.abs(up if isinstance(up, torch.Tensor) else torch.tensor(float(up)))
                if ((c2 - c1) * (up + dn)) < 0.0:
                    c1 = torch.abs(up if isinstance(up, torch.Tensor) else torch.tensor(float(up)))
                    c2 = torch.abs(dn if isinstance(dn, torch.Tensor) else torch.tensor(float(dn)))
        t = ((c1 * t1) + (c2 * t2))
        d = torch.sqrt(torch.sum((t * t) if isinstance((t * t), torch.Tensor) else torch.tensor(float((t * t)))) if isinstance(torch.sum((t * t) if isinstance((t * t), torch.Tensor) else torch.tensor(float((t * t)))), torch.Tensor) else torch.tensor(float(torch.sum((t * t) if isinstance((t * t), torch.Tensor) else torch.tensor(float((t * t)))))))
        if d > 0.0:
            t = (t / d)
        s = (torch.sqrt(torch.sum((t2 * t2) if isinstance((t2 * t2), torch.Tensor) else torch.tensor(float((t2 * t2)))) if isinstance(torch.sum((t2 * t2) if isinstance((t2 * t2), torch.Tensor) else torch.tensor(float((t2 * t2)))), torch.Tensor) else torch.tensor(float(torch.sum((t2 * t2) if isinstance((t2 * t2), torch.Tensor) else torch.tensor(float((t2 * t2))))))) - torch.sqrt(torch.sum((t1 * t1) if isinstance((t1 * t1), torch.Tensor) else torch.tensor(float((t1 * t1)))) if isinstance(torch.sum((t1 * t1) if isinstance((t1 * t1), torch.Tensor) else torch.tensor(float((t1 * t1)))), torch.Tensor) else torch.tensor(float(torch.sum((t1 * t1) if isinstance((t1 * t1), torch.Tensor) else torch.tensor(float((t1 * t1))))))))
        if old > 0.5:
            s = torch.sum(((t2 - t1) * t) if isinstance(((t2 - t1) * t), torch.Tensor) else torch.tensor(float(((t2 - t1) * t))))
        F[int(j)] = (G[int(j)] + (((0.1 * s) - torch.sum((G[int(j)] * t) if isinstance((G[int(j)] * t), torch.Tensor) else torch.tensor(float((G[int(j)] * t))))) * t))
    F[int(0)] = (0.0 * G[int(0)])
    F[int((m - 1))] = (0.0 * G[int(0)])
    return top

def offsets(x, p):
    one = torch.exp(torch.zeros(int(len(x)), int(1), device=DEVICE) if isinstance(torch.zeros(int(len(x)), int(1), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(len(x)), int(1), device=DEVICE))))
    y = (x[int(p)] * 1.0)
    return ((x * 1.0) - (one @ torch.stack([torch.as_tensor(y)])))

def lengths(D, p):
    c = torch.tensor([[1.0], [1.0], [1.0]], device=DEVICE)
    q = ((D * D) @ c)
    q[int(p), int(0)] = 1.0
    return (q ** 0.5)

def idpp_interpolate(r, free, old):
    m = len(r)
    n = len(r[int(0)])
    v = torch.zeros(int(m), int(n), int(3), device=DEVICE)
    F = torch.zeros(int(m), int(n), int(3), device=DEVICE)
    E = torch.zeros(int(m), device=DEVICE)
    c = torch.tensor([[1.0, 1.0, 1.0]], device=DEVICE)
    f = 1.0
    k = 0.0
    for b in range(int(0), int((m - 2))):
        r[int((b + 1))] = (r[int(0)] + (((b + 1.0) / (m - 1.0)) * (r[int((m - 1))] - r[int(0)])))
    for s in range(int(0), int(100)):
        if f >= 0.1:
            F = (0.0 * F)
            E = (0.0 * E)
            for p in range(int(0), int(n)):
                d0 = lengths(offsets(r[int(0)], p), p)
                d1 = lengths(offsets(r[int((m - 1))], p), p)
                for b in range(int(0), int((m - 2))):
                    D = offsets(r[int((b + 1))], p)
                    d = lengths(D, p)
                    g = ((d - d0) - (((b + 1.0) / (m - 1.0)) * (d1 - d0)))
                    E[int((b + 1))] = (E[int((b + 1))] + (0.5 * torch.sum(((g * g) / (d ** 4.0)) if isinstance(((g * g) / (d ** 4.0)), torch.Tensor) else torch.tensor(float(((g * g) / (d ** 4.0)))))))
                    F[int((b + 1))] = (F[int((b + 1))] - ((2.0 * (((g * (1.0 - ((2.0 * g) / d))) / (d ** 5.0)) @ c)) * D))
            for p in range(int(0), int(n)):
                F[:, int(p)] = (free[int(p)] * F[:, int(p)])
            neb_forces(r, F, E, old)
            f = band_force(F)
        if f >= 0.1:
            if k > 0.5:
                v = (v + (0.1 * F))
                a = (torch.sum((v * F) if isinstance((v * F), torch.Tensor) else torch.tensor(float((v * F)))) / torch.sum((F * F) if isinstance((F * F), torch.Tensor) else torch.tensor(float((F * F)))))
                if a < 0.0:
                    a = 0.0
                v = (a * F)
            v = (v + (0.1 * F))
            h = (0.2 / (1e-06 + (0.2 * band_force(v))))
            if h > 1.0:
                h = 1.0
            for b in range(int(0), int(m)):
                r[int(b)] = (r[int(b)] + ((h * 0.2) * v[int(b)]))
            k = (k + 1.0)
    return k

def band_energies(r, F, E):
    for b in range(int(0), int(len(r))):
        x = detach_grad((r[int(b)] * 1.0))
        e = lj_energy(x)
        g = detach(compute_grad(e, x))
        E[int(b)] = detach(e)
        F[int(b)] = (0.0 - g)
    return 0.0

def relax_band(r, fmax, steps):
    st = torch.stack([torch.as_tensor(0.1), torch.as_tensor(0.1), torch.as_tensor((0.0 - 1.0))])
    v = (0.0 * r)
    F = (0.0 * r)
    E = torch.zeros(int(len(r)), device=DEVICE)
    f = fmax
    for s in range(int(0), int(steps)):
        if f >= fmax:
            band_energies(r, F, E)
            neb_forces(r, F, E, 0.0)
            f = band_force(F)
            if f >= fmax:
                fire_step(r, v, F, st)
    return E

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
top = torch.tensor([[0.0, 0.0, 0.9], [0.65, 0.0, 0.0], [(-0.325), 0.563, 0.0], [(-0.325), (-0.563), 0.0]], device=DEVICE)
below = torch.tensor([[0.0, 0.0, (-0.9)], [0.65, 0.0, 0.0], [(-0.325), 0.563, 0.0], [(-0.325), (-0.563), 0.0]], device=DEVICE)
free = torch.tensor([1.0, 1.0, 1.0, 1.0], device=DEVICE)
print(relax(top, 0.01, 200.0))
print(relax(below, 0.01, 200.0))
r = torch.zeros(int(9), int(4), int(3), device=DEVICE)
r[int(0)] = top
r[int(8)] = below
print(idpp_interpolate(r, free, 0.0))
E = relax_band(r, 0.05, 200.0)
print(E)
print((max(E) - E[int(0)]))