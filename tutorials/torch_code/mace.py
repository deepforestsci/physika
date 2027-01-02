import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def neighbor_list(r, cell, pbc):
    g = cell.inverse()
    f = (r @ g)
    m = torch.floor((pbc * (((6.0 * g.norm(2, 0)) + f.amax(0)) - f.amin(0))))
    k = (torch.zeros(int(((2 * m[int(0)]) + 1)), int(((2 * m[int(1)]) + 1)), int(((2 * m[int(2)]) + 1)), device=DEVICE).eq(0).nonzero() - m)
    shift = (k @ cell)
    d = ((r + shift.reshape((-1), 1, 1, 3)) - r.reshape((-1), 1, 3)).norm(2, 3)
    near = (d.gt(0.0) * d.lt(6.0)).nonzero()
    edges = torch.zeros(int(len(near)), int(5), device=DEVICE)
    edges[:, int(0):int(2)] = near[:, int(1):int(3)]
    edges[:, int(2):int(5)] = shift.index_select(0, near[:, int(0)])
    return edges

def envelope(x):
    u = (1.0 - detach(x))
    inside = (0.5 + ((0.5 * u) / (torch.abs(u if isinstance(u, torch.Tensor) else torch.tensor(float(u))) + 1e-12)))
    return (inside * (((1.0 - (21.0 * (x ** 5.0))) + (35.0 * (x ** 6.0))) - (15.0 * (x ** 7.0))))

def radial_basis(d, r0):
    x = (d / r0)
    y = (1.0 / (1.0 + ((1.0805 * (x ** 0.9183)) / (1.0 + (x ** (0.9183 - 4.5791))))))
    f = envelope((d / 6.0))
    b = torch.zeros(int(10), int(len(d[int(0)])), device=DEVICE)
    for q in range(int(0), int(10)):
        w = ((torch.sin(((((q + 1.0) * 3.141592653589793) / 6.0) * y) if isinstance(((((q + 1.0) * 3.141592653589793) / 6.0) * y), torch.Tensor) else torch.tensor(float(((((q + 1.0) * 3.141592653589793) / 6.0) * y)))) / y) * f)
        b[int(q)] = (torch.sqrt((1.0 / 3.0) if isinstance((1.0 / 3.0), torch.Tensor) else torch.tensor(float((1.0 / 3.0)))) * w[int(0)])
    return torch.transpose(b, 0, 1)

def pair_repulsion(d, za, zb, r0):
    x = ((d * ((za ** 0.3) + (zb ** 0.3))) / (0.4543 * 0.529))
    phi = ((((0.1818 * torch.exp(((-3.2) * x) if isinstance(((-3.2) * x), torch.Tensor) else torch.tensor(float(((-3.2) * x))))) + (0.5099 * torch.exp(((-0.9423) * x) if isinstance(((-0.9423) * x), torch.Tensor) else torch.tensor(float(((-0.9423) * x)))))) + (0.2802 * torch.exp(((-0.4028) * x) if isinstance(((-0.4028) * x), torch.Tensor) else torch.tensor(float(((-0.4028) * x)))))) + (0.02817 * torch.exp(((-0.2016) * x) if isinstance(((-0.2016) * x), torch.Tensor) else torch.tensor(float(((-0.2016) * x))))))
    return torch.sum(((((((0.5 * 14.3996) * za) * zb) / d) * phi) * envelope((d / (2.0 * r0)))) if isinstance(((((((0.5 * 14.3996) * za) * zb) / d) * phi) * envelope((d / (2.0 * r0)))), torch.Tensor) else torch.tensor(float(((((((0.5 * 14.3996) * za) * zb) / d) * phi) * envelope((d / (2.0 * r0)))))))

def spherical_harmonics(x, y, z):
    Y = torch.zeros(int(16), int(len(x)), device=DEVICE)
    Y[int(0)] = (1.0 + (0.0 * x))
    Y[int(1)] = (torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0))) * x)
    Y[int(2)] = (torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0))) * y)
    Y[int(3)] = (torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0))) * z)
    Y[int(4)] = ((torch.sqrt(15.0 if isinstance(15.0, torch.Tensor) else torch.tensor(float(15.0))) * x) * z)
    Y[int(5)] = ((torch.sqrt(15.0 if isinstance(15.0, torch.Tensor) else torch.tensor(float(15.0))) * x) * y)
    Y[int(6)] = (torch.sqrt(5.0 if isinstance(5.0, torch.Tensor) else torch.tensor(float(5.0))) * ((y * y) - (0.5 * ((x * x) + (z * z)))))
    Y[int(7)] = ((torch.sqrt(15.0 if isinstance(15.0, torch.Tensor) else torch.tensor(float(15.0))) * y) * z)
    Y[int(8)] = (torch.sqrt(3.75 if isinstance(3.75, torch.Tensor) else torch.tensor(float(3.75))) * ((z * z) - (x * x)))
    Y[int(9)] = ((torch.sqrt(4.375 if isinstance(4.375, torch.Tensor) else torch.tensor(float(4.375))) * x) * (((3.0 * z) * z) - (x * x)))
    Y[int(10)] = (((torch.sqrt(105.0 if isinstance(105.0, torch.Tensor) else torch.tensor(float(105.0))) * x) * y) * z)
    Y[int(11)] = ((torch.sqrt(2.625 if isinstance(2.625, torch.Tensor) else torch.tensor(float(2.625))) * x) * ((((4.0 * y) * y) - (x * x)) - (z * z)))
    Y[int(12)] = ((torch.sqrt(1.75 if isinstance(1.75, torch.Tensor) else torch.tensor(float(1.75))) * y) * ((((2.0 * y) * y) - ((3.0 * x) * x)) - ((3.0 * z) * z)))
    Y[int(13)] = ((torch.sqrt(2.625 if isinstance(2.625, torch.Tensor) else torch.tensor(float(2.625))) * z) * ((((4.0 * y) * y) - (x * x)) - (z * z)))
    Y[int(14)] = ((torch.sqrt(26.25 if isinstance(26.25, torch.Tensor) else torch.tensor(float(26.25))) * y) * ((z * z) - (x * x)))
    Y[int(15)] = ((torch.sqrt(4.375 if isinstance(4.375, torch.Tensor) else torch.tensor(float(4.375))) * z) * ((z * z) - ((3.0 * x) * x)))
    return Y

def silu(x):
    return ((1.6791767923989418 * x) / (1.0 + torch.exp((-x) if isinstance((-x), torch.Tensor) else torch.tensor(float((-x))))))

def radial_net(x, W0, W1, W2, W3):
    y = (silu((silu((silu((x @ W0)) @ W1)) @ W2)) @ W3)
    q = torch.transpose(y, 0, 1)
    p = W3.reshape((-1), (64 * 128))
    return q.reshape(len(p), 128, len(x))

def neighbors(x, W, S, t):
    y = (1.0 - (2.0 / (1.0 + torch.exp((2.0 * ((x @ W) ** 2.0)) if isinstance((2.0 * ((x @ W) ** 2.0)), torch.Tensor) else torch.tensor(float((2.0 * ((x @ W) ** 2.0))))))))
    return torch.stack([torch.as_tensor((torch.transpose(y, 0, 1) @ t))])

def mix(W, h):
    c = int(h.shape[1])
    out = (0.0 * h)
    ell = torch.tensor([0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], device=DEVICE)
    for c in range(int(0), int(len(h[int(0)]))):
        out[:, int(c)] = (W[int(ell[int(c)])] @ h[:, int(c)])
    return out

def interaction(h, Y, f, S, t, density, W, C, out, path):
    a = int(density.shape[0])
    o = int(C.shape[1])
    A = torch.zeros(int(128), int(16), int(len(S)), device=DEVICE)
    hs = (h @ torch.stack([torch.as_tensor(S)]))
    for o in range(int(0), int(len(out))):
        j = path[int(o)]
        x = 0.0
        for a in range(int(0), int(len(C))):
            if torch.sum(torch.abs(C[int(a), int(o)] if isinstance(C[int(a), int(o)], torch.Tensor) else torch.tensor(float(C[int(a), int(o)]))) if isinstance(torch.abs(C[int(a), int(o)] if isinstance(C[int(a), int(o)], torch.Tensor) else torch.tensor(float(C[int(a), int(o)]))), torch.Tensor) else torch.tensor(float(torch.abs(C[int(a), int(o)] if isinstance(C[int(a), int(o)], torch.Tensor) else torch.tensor(float(C[int(a), int(o)])))))) > 0.0:
                x = (x + (hs[:, int(a)] * (C[int(a), int(o):int((o + 1))] @ Y)))
        A[:, int(out[int(o)])] = (A[:, int(out[int(o)])] + (W[int(j)] @ ((x * f[int(j)]) @ t)))
    return (A / (1.0 + density))

def product(A, U1, U2, U3, P1, P2, P3):
    n = len(A[int(0), int(0)])
    A1 = A.reshape(128, 1, 16, n)
    one = torch.exp(torch.zeros(int(1), int(16), device=DEVICE) if isinstance(torch.zeros(int(1), int(16), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(16), device=DEVICE))))
    c = (U1 @ P1)
    c1 = torch.transpose(c, 0, 1)
    c = (U2 @ P2)
    c2 = torch.transpose(c, 0, 1)
    c = (U3 @ P3)
    c3 = torch.transpose(c, 0, 1)
    x = ((c3.reshape(128, (-1), 16) @ A) + c2.reshape(128, (-1), 1))
    x = (one @ (x.reshape(128, (-1), 16, n) * A1))
    x = (x.reshape(128, (-1), n) + c1.reshape(128, (-1), 1))
    x = (one @ (x.reshape(128, (-1), 16, n) * A1))
    return x.reshape(128, (-1), n)

def mace_energy(r, z, cell, pbc):
    n = len(r)
    edges = neighbor_list(detach(r), cell, pbc)
    e = len(edges)
    os = __import__('os')
    w = torch.load(os.path.expanduser('~/.cache/mace/mace-mpa-0-medium-physika.pt'), DEVICE)
    row = w.get('row')
    radii = w.get('radii')
    embed = w.get('embed')
    E0 = w.get('E0')
    S = torch.zeros(int(n), int(e), device=DEVICE)
    T = torch.zeros(int(n), int(e), device=DEVICE)
    for q in range(int(0), int(e)):
        S[int(edges[int(q), int(0)]), int(q)] = 1.0
        T[int(edges[int(q), int(1)]), int(q)] = 1.0
    size = torch.zeros(int(1), int(n), device=DEVICE)
    own = torch.zeros(int(89), int(n), device=DEVICE)
    h = torch.zeros(int(128), int(1), int(n), device=DEVICE)
    base = 0.0
    for p in range(int(0), int(n)):
        size[int(0), int(p)] = radii[int(z[int(p)])]
        own[int(row[int(z[int(p)])]), int(p)] = 1.0
        h[:, int(0), int(p)] = embed[:, int(row[int(z[int(p)])])]
        base = (base + E0[int(row[int(z[int(p)])])])
    t = torch.transpose(T, 0, 1)
    s = torch.transpose(S, 0, 1)
    D = (((t - s) @ r) + edges[:, int(2):int(5)])
    d = torch.sqrt((((D[:, int(0)] ** 2.0) + (D[:, int(1)] ** 2.0)) + (D[:, int(2)] ** 2.0)) if isinstance((((D[:, int(0)] ** 2.0) + (D[:, int(1)] ** 2.0)) + (D[:, int(2)] ** 2.0)), torch.Tensor) else torch.tensor(float((((D[:, int(0)] ** 2.0) + (D[:, int(1)] ** 2.0)) + (D[:, int(2)] ** 2.0)))))
    Y = spherical_harmonics((D[:, int(0)] / d), (D[:, int(1)] / d), (D[:, int(2)] / d))
    d = torch.stack([torch.as_tensor(d)])
    zs = torch.stack([torch.as_tensor(z)])
    h = mix(w.get('up0'), h)
    r0 = (0.5 * ((size @ S) + (size @ T)))
    x = radial_basis(d, r0)
    inner = pair_repulsion(d, (zs @ S), (zs @ T), r0)
    f = radial_net(x, w.get('radial00'), w.get('radial01'), w.get('radial02'), w.get('radial03'))
    A = interaction(h, Y, f, S, t, neighbors(x, w.get('density0'), S, t), w.get('linear0'), w.get('couple0'), w.get('out0'), w.get('path0'))
    skip = w.get('skip0')
    P1 = w.get('P01')
    P2 = w.get('P02')
    P3 = w.get('P03')
    H = torch.zeros(int(128), int(4), int(n), device=DEVICE)
    for q in range(int(0), int(89)):
        if torch.sum(own[int(q)] if isinstance(own[int(q)], torch.Tensor) else torch.tensor(float(own[int(q)]))) > 0.0:
            B = mix(skip[:, int(q)], A)
            o = own[int(q)]
            H = (H + (o.reshape(1, 1, n) * product(B, w.get('U01'), w.get('U02'), w.get('U03'), P1[int(q)], P2[int(q)], P3[int(q)])))
    H = mix(w.get('mix0'), H)
    inner = (inner + torch.sum((w.get('read0') @ H[:, int(0)]) if isinstance((w.get('read0') @ H[:, int(0)]), torch.Tensor) else torch.tensor(float((w.get('read0') @ H[:, int(0)])))))
    f = radial_net(x, w.get('radial10'), w.get('radial11'), w.get('radial12'), w.get('radial13'))
    A = interaction(mix(w.get('up1'), H), Y, f, S, t, neighbors(x, w.get('density1'), S, t), w.get('linear1'), w.get('couple1'), w.get('out1'), w.get('path1'))
    skip = w.get('skip1')
    P1 = w.get('P11')
    P2 = w.get('P12')
    P3 = w.get('P13')
    for q in range(int(0), int(89)):
        if torch.sum(own[int(q)] if isinstance(own[int(q)], torch.Tensor) else torch.tensor(float(own[int(q)]))) > 0.0:
            G = mix(w.get('mix1'), product(A, w.get('U11'), w.get('U12'), w.get('U13'), P1[int(q)], P2[int(q)], P3[int(q)]))
            g = (G[:, int(0)] + (skip[int(0), int(q)] @ H[:, int(0)]))
            inner = (inner + torch.sum((own[int(q)] * (w.get('read2') @ silu((w.get('read1') @ g)))) if isinstance((own[int(q)] * (w.get('read2') @ silu((w.get('read1') @ g)))), torch.Tensor) else torch.tensor(float((own[int(q)] * (w.get('read2') @ silu((w.get('read1') @ g))))))))
    k = w.get('scale_shift')
    return ((base + (k[int(0)] * inner)) + (k[int(1)] * n))

def mace_forces(r, z, cell, pbc):
    return (-compute_grad(lambda _dr: mace_energy(_dr, z, cell, pbc), r))

def weights_found():
    os = __import__('os')
    found = (1.0 * os.path.exists(os.path.expanduser('~/.cache/mace/mace-mpa-0-medium-physika.pt')))
    if found < 0.5:
        print('No MACE weights, example skipped.')
    return found

# === Program ===
r_water = torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [(-0.24), 0.93, 0.0]], device=DEVICE)
z_water = torch.tensor([8.0, 1.0, 1.0], device=DEVICE)
cell_water = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=DEVICE)
pbc_water = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
r_si = torch.tensor([[0.0, 0.0, 0.0], [1.4575, 1.3575, 1.3575]], device=DEVICE)
z_si = torch.tensor([14.0, 14.0], device=DEVICE)
cell_si = torch.tensor([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]], device=DEVICE)
pbc_si = torch.tensor([1.0, 1.0, 1.0], device=DEVICE)
if weights_found() > 0.5:
    print(mace_energy(r_water, z_water, cell_water, pbc_water))
    print(mace_forces(r_water, z_water, cell_water, pbc_water))
    print(mace_energy(r_si, z_si, cell_si, pbc_si))
    print(mace_forces(r_si, z_si, cell_si, pbc_si))