import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def δ(a, b):
    w = (1.0 - torch.abs((a - b) if isinstance((a - b), torch.Tensor) else torch.tensor(float((a - b)))))
    return ((w + torch.abs(w if isinstance(w, torch.Tensor) else torch.tensor(float(w)))) / 2.0)

def mv3(M, v, n_space=None):
    if n_space is None:
        n_space = int(M.shape[0])
    return torch.stack([torch.as_tensor(torch.sum(torch.stack([torch.as_tensor((M[int(i)][int(j)] * v[int(j)])) for j in range(int(n_space))]).float())) for i in range(int(n_space))]).float()

def mv6(M, v, n_spatial=None):
    if n_spatial is None:
        n_spatial = int(M.shape[0])
    return torch.stack([torch.as_tensor(torch.sum(torch.stack([torch.as_tensor((M[int(i)][int(j)] * v[int(j)])) for j in range(int(n_spatial))]).float())) for i in range(int(n_spatial))]).float()

def skew(v):
    n_space = int(v.shape[0])
    K = torch.zeros(int(n_space), int(n_space), device=DEVICE)
    K[int(0), int(1)] = (-v[int(2)])
    K[int(0), int(2)] = v[int(1)]
    K[int(1), int(0)] = v[int(2)]
    K[int(1), int(2)] = (-v[int(0)])
    K[int(2), int(0)] = (-v[int(1)])
    K[int(2), int(1)] = v[int(0)]
    return K

def cross3(a, b, n_space=None):
    if n_space is None:
        n_space = int(a.shape[0])
    return mv3(skew(a), b, n_space)

def rot_axis(axis, q):
    K = skew(axis)
    return ((I3 + (torch.sin(q if isinstance(q, torch.Tensor) else torch.tensor(float(q))) * K)) + ((1.0 - torch.cos(q if isinstance(q, torch.Tensor) else torch.tensor(float(q)))) * (K @ K)))

def rot_rpy(a):
    return ((rot_axis(torch.tensor([0.0, 0.0, 1.0], device=DEVICE), a[int(2)]) @ rot_axis(torch.tensor([0.0, 1.0, 0.0], device=DEVICE), a[int(1)])) @ rot_axis(torch.tensor([1.0, 0.0, 0.0], device=DEVICE), a[int(0)]))

def join6(w, v):
    n_space = int(w.shape[0])
    out = torch.zeros(int(n_spatial), device=DEVICE)
    out[int(0):int(n_space)] = w
    out[int(n_space):int(n_spatial)] = v
    return out

def block6(A, B, C, D):
    n_space = int(A.shape[0])
    out = torch.zeros(int(n_spatial), int(n_spatial), device=DEVICE)
    out[int(0):int(n_space), int(0):int(n_space)] = A
    out[int(0):int(n_space), int(n_space):int(n_spatial)] = B
    out[int(n_space):int(n_spatial), int(0):int(n_space)] = C
    out[int(n_space):int(n_spatial), int(n_space):int(n_spatial)] = D
    return out

def X_motion(E, r):
    return block6(torch.transpose(E, 0, 1), Z3, (Z3 - (torch.transpose(E, 0, 1) @ skew(r))), torch.transpose(E, 0, 1))

def spatial_inertia(m, c, Ic, Id):
    C = skew(c)
    return block6((Ic + (m * (C @ torch.transpose(C, 0, 1)))), (m * C), (m * torch.transpose(C, 0, 1)), (m * Id))

def crm(v):
    n_spatial = int(v.shape[0])
    return block6(skew(v[int(0):int(n_space)]), Z3, skew(v[int(n_space):int(n_spatial)]), skew(v[int(0):int(n_space)]))

def crf(v):
    Vm = crm(v)
    return torch.transpose(Vm, 0, 1)

def moved(m, c, E, r):
    X = X_motion(E, r)
    return ((torch.transpose(X, 0, 1) @ spatial_inertia(m, c, (Ic_urdf * I3), I3)) @ X)

def rot(F, k, n_frames=None, n_space=None):
    if n_frames is None:
        n_frames = int(F.shape[0])
    if n_space is None:
        n_space = int(F.shape[1]) - 1
    return torch.stack([torch.as_tensor(torch.stack([torch.as_tensor(F[int(k)][int(a)][int(b)]) for b in range(int(n_space))]).float()) for a in range(int(n_space))])

def org(F, k, n_frames=None, n_space=None):
    if n_frames is None:
        n_frames = int(F.shape[0])
    if n_space is None:
        n_space = int(F.shape[1]) - 1
    return torch.stack([torch.as_tensor(F[int(k)][int(n_space)][int(b)]) for b in range(int(n_space))]).float()

def clipv(x, h):
    return ((torch.abs((x + h) if isinstance((x + h), torch.Tensor) else torch.tensor(float((x + h)))) - torch.abs((x - h) if isinstance((x - h), torch.Tensor) else torch.tensor(float((x - h))))) / 2.0)

def box_contact(F, k, pb):
    n_space = int(F.shape[1]) - 1
    Rm = rot(F, k)
    c = org(F, k)
    rel = mv3(torch.transpose(Rm, 0, 1), (pb - c))
    cp = torch.stack([clipv(rel[int(i)], box_h[int(i)]) for _fi_i in range(int(n_space)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    diff = (rel - cp)
    ln = torch.sqrt((diff @ diff) if isinstance((diff @ diff), torch.Tensor) else torch.tensor(float((diff @ diff))))
    Rd = mv3(Rm, diff)
    nbx = ((-Rd) / ln)
    pa = (mv3(Rm, cp) + c)
    dist = (ln - r_ball)
    pbw = (pa - (dist * nbx))
    out = torch.zeros(int(n_cd), device=DEVICE)
    out[int(0)] = dist
    out[int(1):int((1 + n_space))] = nbx
    out[int((1 + n_space)):int((1 + (2 * n_space)))] = pa
    out[int((1 + (2 * n_space))):int(n_cd)] = pbw
    return out

def friction_dir(nb, lat, ll, tol):
    n_space = int(nb.shape[0])
    fr = torch.stack([(lat[int(i)] / (ll + eps_dir)) for _fi_i in range(int(n_space)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    if ll < tol:
        if (nb[int(2)] * nb[int(2)]) > 0.5:
            a = ((nb[int(1)] * nb[int(1)]) + (nb[int(2)] * nb[int(2)]))
            kk = (1.0 / torch.sqrt(a if isinstance(a, torch.Tensor) else torch.tensor(float(a))))
            fr = torch.stack([((δ(i, 1) * ((-nb[int(2)]) * kk)) + (δ(i, 2) * (nb[int(1)] * kk))) for _fi_i in range(int(n_space)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
        else:
            a2 = ((nb[int(0)] * nb[int(0)]) + (nb[int(1)] * nb[int(1)]))
            k2 = (1.0 / torch.sqrt(a2 if isinstance(a2, torch.Tensor) else torch.tensor(float(a2))))
            fr = torch.stack([((δ(i, 0) * ((-nb[int(1)]) * k2)) + (δ(i, 1) * (nb[int(0)] * k2))) for _fi_i in range(int(n_space)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    return fr

def pgs(A, b):
    n_rows = int(A.shape[0])
    x = torch.zeros(int(n_rows), device=DEVICE)
    for it in range(int(0), int(n_sweeps)):
        for i in range(int(0), int(n_rows)):
            d = torch.sum(torch.stack([(((1.0 - δ(i, j)) * A[int(i), int(j)]) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(((1.0 - δ(i, j)) * A[int(i), int(j)]) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(((1.0 - δ(i, j)) * A[int(i), int(j)]) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]))))
            xi = ((b[int(i)] - d) / A[int(i), int(i)])
            lo = 0.0
            hi = normal_cap
            if i >= n_fingers:
                s = torch.sum(torch.stack([(δ(j, (i - n_fingers)) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(δ(j, (i - n_fingers)) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(δ(j, (i - n_fingers)) * x[int(j)]) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]))))
                if s <= 0.0:
                    s = 1.0
                lo = ((-μ) * s)
                hi = (μ * s)
            if xi < lo:
                xi = lo
            if xi > hi:
                xi = hi
            x = torch.stack([(x[int(j)] + (δ(i, j) * (xi - x[int(j)]))) for _fi_j in range(int(n_rows)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
    return x

def delassus(ra, rb, W):
    n_rows = int(ra.shape[0])
    n_joints = int(ra.shape[1])
    n_ball = int(rb.shape[1])
    return torch.stack([torch.stack([((torch.sum(torch.stack([(ra[int(r), int(j)] * W[int(s), int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(ra[int(r), int(j)] * W[int(s), int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(ra[int(r), int(j)] * W[int(s), int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])))) + torch.sum(torch.stack([((rb[int(r), int(j)] * Mb_inv[int(j)]) * rb[int(s), int(j)]) for _fi_j in range(int(n_ball)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([((rb[int(r), int(j)] * Mb_inv[int(j)]) * rb[int(s), int(j)]) for _fi_j in range(int(n_ball)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([((rb[int(r), int(j)] * Mb_inv[int(j)]) * rb[int(s), int(j)]) for _fi_j in range(int(n_ball)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]))))) + (cfm * δ(r, s))) for _fi_s in range(int(n_rows)) for s in [torch.tensor(float(_fi_s), device=DEVICE)]]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]])

def L(T):
    return sim.loss(sim.rollout(z0, T))

# === Classes ===
class Panda(nn.Module):
    def __init__(self, parent, jt, axis, ET, rT, Is):
        super().__init__()
        self.parent = torch.as_tensor(parent).float()
        self.jt = torch.as_tensor(jt).float()
        self.axis = torch.as_tensor(axis).float()
        self.ET = torch.as_tensor(ET).float()
        self.rT = torch.as_tensor(rT).float()
        self.Is = torch.as_tensor(Is).float()

    def joint_transform(self, q, j):
        this = self
        q = torch.as_tensor(q, device=DEVICE).float()
        E = (self.ET[int(j)] @ rot_axis(self.axis[int(j)], (q[int(j)] * (1.0 - self.jt[int(j)]))))
        r = (self.rT[int(j)] + mv3(self.ET[int(j)], (self.axis[int(j)] * (q[int(j)] * self.jt[int(j)]))))
        return X_motion(E, r)

    def joint_axis(self, j):
        this = self
        return join6((self.axis[int(j)] * (1.0 - self.jt[int(j)])), (self.axis[int(j)] * self.jt[int(j)]))

    def q_ddot(self, q, q_dot, τ, gr):
        this = self
        n_joints = int(q.shape[0])
        n_space = int(gr.shape[0])
        n_spatial = int(self.Is.shape[1])
        q = torch.as_tensor(q, device=DEVICE).float()
        q_dot = torch.as_tensor(q_dot, device=DEVICE).float()
        τ = torch.as_tensor(τ, device=DEVICE).float()
        gr = torch.as_tensor(gr, device=DEVICE).float()
        X = torch.zeros(int(n_joints), int(n_spatial), int(n_spatial), device=DEVICE)
        IA = torch.zeros(int(n_joints), int(n_spatial), int(n_spatial), device=DEVICE)
        S = torch.zeros(int(n_joints), int(n_spatial), device=DEVICE)
        cc = torch.zeros(int(n_joints), int(n_spatial), device=DEVICE)
        v = torch.zeros(int(n_frames), int(n_spatial), device=DEVICE)
        pA = torch.zeros(int(n_joints), int(n_spatial), device=DEVICE)
        a = torch.zeros(int(n_frames), int(n_spatial), device=DEVICE)
        z3 = torch.zeros(int(n_space), device=DEVICE)
        q_dd = torch.zeros(int(n_joints), device=DEVICE)
        for i in range(int(0), int(n_joints)):
            Xi = self.joint_transform(q, i)
            Si = self.joint_axis(i)
            vJ = (q_dot[int(i)] * Si)
            vi = (mv6(Xi, v[int(self.parent[int(i)])]) + vJ)
            X[int(i)] = Xi
            S[int(i)] = Si
            v = torch.stack([(v[int(k)] + (δ(i, k) * vi)) for _fi_k in range(int(n_frames)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
            cc[int(i)] = mv6(crm(vi), vJ)
            IA[int(i)] = self.Is[int(i)]
            pA[int(i)] = (-mv6(crf(vi), mv6(self.Is[int(i)], vi)))
        for t in range(int(0), int(n_joints)):
            j = ((n_joints - 1) - t)
            Uj = mv6(IA[int(j)], S[int(j)])
            dj = (S[int(j)] @ Uj)
            uj = (τ[int(j)] - (S[int(j)] @ pA[int(j)]))
            Ia = (IA[int(j)] - ((1.0 / dj) * torch.stack([torch.stack([(Uj[int(r)] * Uj[int(c)]) for _fi_c in range(int(n_spatial)) for c in [torch.tensor(float(_fi_c), device=DEVICE)]]) for _fi_r in range(int(n_spatial)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]])))
            pa = ((pA[int(j)] + mv6(Ia, cc[int(j)])) + ((uj / dj) * Uj))
            Xc = X[int(j)]
            IA = torch.stack([(IA[int(k)] + (δ(self.parent[int(j)], k) * ((torch.transpose(Xc, 0, 1) @ Ia) @ Xc))) for _fi_k in range(int(n_joints)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
            pA = torch.stack([(pA[int(k)] + (δ(self.parent[int(j)], k) * mv6(torch.transpose(Xc, 0, 1), pa))) for _fi_k in range(int(n_joints)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
        a[int(n_joints)] = join6(z3, (-gr))
        for i in range(int(0), int(n_joints)):
            a1 = (mv6(X[int(i)], a[int(self.parent[int(i)])]) + cc[int(i)])
            Ui = mv6(IA[int(i)], S[int(i)])
            qi = (((τ[int(i)] - (S[int(i)] @ pA[int(i)])) - (Ui @ a1)) / (S[int(i)] @ Ui))
            q_dd[int(i)] = qi
            a = torch.stack([(a[int(k)] + (δ(i, k) * (a1 + (qi * S[int(i)])))) for _fi_k in range(int(n_frames)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
        return q_dd

    def frames(self, q):
        this = self
        n_joints = int(q.shape[0])
        n_space = int(self.axis.shape[1])
        q = torch.as_tensor(q, device=DEVICE).float()
        F = torch.zeros(int(n_frames), int((n_space + 1)), int(n_space), device=DEVICE)
        F[int(n_joints), int(0):int(n_space)] = I3
        for i in range(int(0), int(n_joints)):
            Rp = rot(F, self.parent[int(i)])
            Ri = ((Rp @ self.ET[int(i)]) @ rot_axis(self.axis[int(i)], (q[int(i)] * (1.0 - self.jt[int(i)]))))
            ri = (org(F, self.parent[int(i)]) + mv3(Rp, (self.rT[int(i)] + mv3(self.ET[int(i)], (self.axis[int(i)] * (q[int(i)] * self.jt[int(i)]))))))
            F[int(i), int(0):int(n_space)] = Ri
            F[int(i), int(n_space)] = ri
        return F

    def point_jacobian(self, F, link, c):
        this = self
        n_space = int(F.shape[1]) - 1
        n_joints = int(self.parent.shape[0])
        F = torch.as_tensor(F, device=DEVICE).float()
        link = torch.as_tensor(link, device=DEVICE).float()
        c = torch.as_tensor(c, device=DEVICE).float()
        Jc = torch.zeros(int(n_joints), int(n_space), device=DEVICE)
        k = link
        for t in range(int(0), int(n_joints)):
            if k > (-0.5):
                zk = mv3(rot(F, k), self.axis[int(k)])
                col = (((1.0 - self.jt[int(k)]) * cross3(zk, (c - org(F, k)))) + (self.jt[int(k)] * zk))
                Jc = torch.stack([(Jc[int(j)] + (δ(k, j) * col)) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
                k = self.parent[int(k)]
        return Jc

    def Minv(self, q, v):
        this = self
        n_joints = int(q.shape[0])
        n_space = int(self.axis.shape[1])
        q = torch.as_tensor(q, device=DEVICE).float()
        v = torch.as_tensor(v, device=DEVICE).float()
        z9 = torch.zeros(int(n_joints), device=DEVICE)
        z3 = torch.zeros(int(n_space), device=DEVICE)
        s = torch.sum(torch.stack([torch.abs(v[int(i)] if isinstance(v[int(i)], torch.Tensor) else torch.tensor(float(v[int(i)]))) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]) if isinstance(torch.stack([torch.abs(v[int(i)] if isinstance(v[int(i)], torch.Tensor) else torch.tensor(float(v[int(i)]))) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([torch.abs(v[int(i)] if isinstance(v[int(i)], torch.Tensor) else torch.tensor(float(v[int(i)]))) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]]))))
        res = torch.zeros(int(n_joints), device=DEVICE)
        if s > 0.0:
            res = self.q_ddot(q, z9, v, z3)
        return res

class Throw(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.add_module('arm', arm)

    def contact_rows(self, F, link, cd, qd, pb, vb, wb):
        this = self
        n_space = int(F.shape[1]) - 1
        n_cd = int(cd.shape[0])
        n_joints = int(qd.shape[0])
        F = torch.as_tensor(F, device=DEVICE).float()
        cd = torch.as_tensor(cd, device=DEVICE).float()
        qd = torch.as_tensor(qd, device=DEVICE).float()
        pb = torch.as_tensor(pb, device=DEVICE).float()
        vb = torch.as_tensor(vb, device=DEVICE).float()
        wb = torch.as_tensor(wb, device=DEVICE).float()
        out = torch.zeros(int(2), int(n_cols), device=DEVICE)
        if cd[int(0)] < 0.0:
            nb = cd[int(1):int((1 + n_space))]
            Jc = self.arm.point_jacobian(F, link, cd[int((1 + n_space)):int((1 + (2 * n_space)))])
            va = torch.stack([torch.sum(torch.stack([(Jc[int(j), int(a)] * qd[int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(Jc[int(j), int(a)] * qd[int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(Jc[int(j), int(a)] * qd[int(j)]) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])))) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]])
            rb = (cd[int((1 + (2 * n_space))):int(n_cd)] - pb)
            rel = ((va - vb) - cross3(wb, rb))
            nrv = (nb @ rel)
            lat = (rel - (nrv * nb))
            fr = friction_dir(nb, lat, torch.sqrt(((lat @ lat) + eps_len) if isinstance(((lat @ lat) + eps_len), torch.Tensor) else torch.tensor(float(((lat @ lat) + eps_len)))), slide_tol)
            b_n = ((-nrv) - ((erp * cd[int(0)]) / Δt))
            b_f = (-(fr @ rel))
            out[int(0), int(0):int(n_joints)] = torch.stack([torch.sum(torch.stack([(Jc[int(j), int(a)] * nb[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]]) if isinstance(torch.stack([(Jc[int(j), int(a)] * nb[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(Jc[int(j), int(a)] * nb[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]])))) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
            out[int(1), int(0):int(n_joints)] = torch.stack([torch.sum(torch.stack([(Jc[int(j), int(a)] * fr[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]]) if isinstance(torch.stack([(Jc[int(j), int(a)] * fr[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(Jc[int(j), int(a)] * fr[int(a)]) for _fi_a in range(int(n_space)) for a in [torch.tensor(float(_fi_a), device=DEVICE)]])))) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
            out[int(0), int(n_joints):int((n_joints + n_space))] = cross3(rb, nb)
            out[int(0), int((n_joints + n_space)):int((n_joints + n_ball))] = nb
            out[int(1), int(n_joints):int((n_joints + n_space))] = cross3(rb, fr)
            out[int(1), int((n_joints + n_space)):int((n_joints + n_ball))] = fr
            out[int(0), int((n_cols - 1))] = b_n
            out[int(1), int((n_cols - 1))] = b_f
        return out

    def contact_delta(self, q, qd, pb, vb, wb):
        this = self
        n_joints = int(q.shape[0])
        q = torch.as_tensor(q, device=DEVICE).float()
        qd = torch.as_tensor(qd, device=DEVICE).float()
        pb = torch.as_tensor(pb, device=DEVICE).float()
        vb = torch.as_tensor(vb, device=DEVICE).float()
        wb = torch.as_tensor(wb, device=DEVICE).float()
        res = torch.zeros(int((n_joints + n_ball)), device=DEVICE)
        F = self.arm.frames(q)
        touching = 0.0
        c = torch.zeros(int(n_fingers), int(n_cd), device=DEVICE)
        for f in range(int(0), int(n_fingers)):
            c[int(f)] = box_contact(F, (fingers + f), pb)
            if c[int(f), int(0)] < 0.0:
                touching = 1.0
        if touching > 0.5:
            ra = torch.zeros(int(n_rows), int(n_joints), device=DEVICE)
            rb = torch.zeros(int(n_rows), int(n_ball), device=DEVICE)
            bv = torch.zeros(int(n_rows), device=DEVICE)
            for f in range(int(0), int(n_fingers)):
                r = self.contact_rows(F, (fingers + f), c[int(f)], qd, pb, vb, wb)
                ra[int(f)] = r[int(0), int(0):int(n_joints)]
                ra[int((n_fingers + f))] = r[int(1), int(0):int(n_joints)]
                rb[int(f)] = r[int(0), int(n_joints):int((n_cols - 1))]
                rb[int((n_fingers + f))] = r[int(1), int(n_joints):int((n_cols - 1))]
                bv[int(f)] = r[int(0), int((n_cols - 1))]
                bv[int((n_fingers + f))] = r[int(1), int((n_cols - 1))]
            W = torch.stack([self.arm.Minv(q, ra[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]])
            A = delassus(ra, rb, W)
            x = pgs(A, bv)
            cf = torch.zeros(int(n_rows), device=DEVICE)
            cf[int(0):int(n_fingers)] = x[int(0):int(n_fingers)]
            cf[int(n_fingers):int(n_rows)] = x[int(0):int(n_fingers)]
            res[int(0):int(n_joints)] = torch.stack([torch.sum(torch.stack([(W[int(r), int(j)] * cf[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]]) if isinstance(torch.stack([(W[int(r), int(j)] * cf[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(W[int(r), int(j)] * cf[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]])))) for _fi_j in range(int(n_joints)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
            res[int(n_joints):int((n_joints + n_ball))] = torch.stack([((-Mb_inv[int(k)]) * torch.sum(torch.stack([(rb[int(r), int(k)] * x[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]]) if isinstance(torch.stack([(rb[int(r), int(k)] * x[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(rb[int(r), int(k)] * x[int(r)]) for _fi_r in range(int(n_rows)) for r in [torch.tensor(float(_fi_r), device=DEVICE)]]))))) for _fi_k in range(int(n_ball)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
        return res

    def step(self, z, τ):
        this = self
        n_z = int(z.shape[0])
        n_joints = int(τ.shape[0])
        z = torch.as_tensor(z, device=DEVICE).float()
        τ = torch.as_tensor(τ, device=DEVICE).float()
        q = z[int(0):int(n_joints)]
        q_dot = z[int(n_joints):int(z_ball)]
        p = z[int(z_ball):int((z_ball + n_space))]
        v = z[int((z_ball + n_space)):int((z_ball + (2 * n_space)))]
        ω = z[int((z_ball + (2 * n_space))):int((z_ball + (3 * n_space)))]
        gv = g
        q_dot_free = (q_dot + (Δt * self.arm.q_ddot(q, q_dot, τ, gv)))
        v_free = (v + (Δt * g))
        dl = self.contact_delta(q, q_dot_free, p, v_free, ω)
        q_dot_new = (q_dot_free + dl[int(0):int(n_joints)])
        v_new = (v_free + dl[int((n_joints + n_space)):int((n_joints + n_ball))])
        q_new = (q + (Δt * q_dot_new))
        z_new = torch.zeros(int(n_z), device=DEVICE)
        z_new[int(0):int(n_joints)] = torch.stack([(q_new[int(i)] + (clampable[int(i)] * (clipv(q_new[int(i)], joint_limit) - q_new[int(i)]))) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
        z_new[int(n_joints):int(z_ball)] = q_dot_new
        z_new[int(z_ball):int((z_ball + n_space))] = (p + (Δt * v_new))
        z_new[int((z_ball + n_space)):int((z_ball + (2 * n_space)))] = v_new
        z_new[int((z_ball + (2 * n_space))):int((z_ball + (3 * n_space)))] = (ω + dl[int(n_joints):int((n_joints + n_space))])
        return z_new

    def end_position(self, z):
        this = self
        z = torch.as_tensor(z, device=DEVICE).float()
        return z[int(z_ball):int((z_ball + n_space))]

    def loss(self, z):
        this = self
        z = torch.as_tensor(z, device=DEVICE).float()
        d = (self.end_position(z) - target)
        return torch.sqrt(((d @ d) / 3.0) if isinstance(((d @ d) / 3.0), torch.Tensor) else torch.tensor(float(((d @ d) / 3.0))))

    def rollout(self, z0, T):
        this = self
        n_h = int(T.shape[0])
        z0 = torch.as_tensor(z0, device=DEVICE).float()
        T = torch.as_tensor(T, device=DEVICE).float()
        z = z0
        for k in range(int(0), int(n_h)):
            z = self.step(z, T[int(k)])
        return z

# === Program ===
n_space = 3
n_spatial = (2 * n_space)
n_joints = 9
n_fingers = 2
fingers = (n_joints - n_fingers)
n_frames = (n_joints + 1)
n_ball = n_spatial
n_cd = (1 + (3 * n_space))
n_rows = (2 * n_fingers)
n_cols = ((n_joints + n_ball) + 1)
z_ball = (2 * n_joints)
n_z = (z_ball + (3 * n_space))
Δt = 0.01
g = torch.stack([torch.as_tensor(0.0), torch.as_tensor(0.0), torch.as_tensor(((-1.0) / 980.0))])
p_0 = torch.tensor([0.090644, (-0.008667), 0.82423], device=DEVICE)
q_0 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02], device=DEVICE)
I3 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=DEVICE)
Z3 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device=DEVICE)
parent = torch.tensor([(-1.0), 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0], device=DEVICE)
jt = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], device=DEVICE)
axis = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, (-1.0), 0.0]], device=DEVICE)
xyz = torch.tensor([[0.0, 0.0, 0.333], [0.0, 0.0, 0.0], [0.0, (-0.316), 0.0], [0.0825, 0.0, 0.0], [(-0.0825), 0.384, 0.0], [0.0, 0.0, 0.0], [0.088, 0.0, 0.0], [0.0, 0.0, 0.0584], [0.0, 0.0, 0.0584]], device=DEVICE)
rpy = torch.tensor([[0.0, 0.0, 0.0], [(-1.57079632679), 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [(-1.57079632679), 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device=DEVICE)
mass = torch.tensor([2.7, 2.73, 2.04, 2.08, 3.0, 1.3, 0.2, 3.0, 3.0], device=DEVICE)
com = torch.tensor([[0.0, (-0.04), (-0.05)], [0.0, (-0.04), 0.06], [0.01, 0.01, (-0.05)], [(-0.03), 0.03, 0.02], [0.0, 0.04, (-0.12)], [0.04, 0.0, 0.0], [0.0, 0.0, 0.08], [0.0, 0.01, 0.02], [0.0, (-0.01), 0.02]], device=DEVICE)
Ic_urdf, hand_body = 0.1, 6.0
fx_xyz = torch.tensor([[0.0, 0.0, 0.107], [0.0, 0.0, 0.0]], device=DEVICE)
fx_rpy = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, (-0.785398163397)]], device=DEVICE)
gt_xyz = torch.tensor([0.0, 0.0, 0.105], device=DEVICE)
gt_rpy = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
hand_com = torch.tensor([0.0, 0.0, 0.04], device=DEVICE)
zero_com = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
hand_mass, zero_mass = 0.81, 0.0
E1 = rot_rpy(fx_rpy[int(0)])
Eh = (E1 @ rot_rpy(fx_rpy[int(1)]))
rh = (fx_xyz[int(0)] + mv3(E1, fx_xyz[int((1 + 0))], 3))
Eg = (Eh @ rot_rpy(gt_rpy))
rg = (rh + mv3(Eh, gt_xyz, 3))
ET = torch.stack([rot_rpy(rpy[int(i)]) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
rT = torch.stack([xyz[int(i)] for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
for f in range(int(0), int(n_fingers)):
    ET[int((fingers + f))] = (Eh @ ET[int((fingers + f))])
    rT[int((fingers + f))] = (rh + mv3(Eh, xyz[int((fingers + f))]))
Is = torch.stack([(spatial_inertia(mass[int(i)], com[int(i)], (Ic_urdf * I3), I3) + (δ(i, hand_body) * ((moved(zero_mass, zero_com, E1, fx_xyz[int(0)]) + moved(hand_mass, hand_com, Eh, rh)) + moved(zero_mass, zero_com, Eg, rg)))) for _fi_i in range(int(n_joints)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
panda = Panda(parent, jt, axis, ET, rT, Is).to(DEVICE)
r_ball, m_ball, I_ball = 0.01, 0.05, 1.0
box_h = torch.tensor([0.01, 0.01, 0.05], device=DEVICE)
μ, erp, cfm, slide_tol = 2.0, 0.01, 1e-05, 0.0001
n_sweeps = 50
normal_cap, joint_limit = 1000.0, 0.1
eps_dir, eps_len = 1e-10, 1e-13
clampable = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], device=DEVICE)
Mb_inv = torch.stack([torch.as_tensor((1.0 / I_ball)), torch.as_tensor((1.0 / I_ball)), torch.as_tensor((1.0 / I_ball)), torch.as_tensor((1.0 / m_ball)), torch.as_tensor((1.0 / m_ball)), torch.as_tensor((1.0 / m_ball))])
n_h = 6
target = torch.tensor([0.2679, 0.2135, 0.6616], device=DEVICE)
sim = Throw(panda).to(DEVICE)
lr, β_1, β_2, ε = 0.001, 0.9, 0.999, 1e-08
epochs = 3
z0 = torch.zeros(int(n_z), device=DEVICE)
z0[int(0):int(n_joints)] = q_0
z0[int(z_ball):int((z_ball + n_space))] = p_0
F0 = panda.frames(q_0)
print(print(org(F0, 6)))
c_1 = box_contact(F0, fingers, p_0)
c_2 = box_contact(F0, (fingers + 1), p_0)
print(print(c_1[int(0)]))
print(print(c_2[int(0)]))
T = torch.as_tensor(torch.zeros(int(n_h), int(n_joints), device=DEVICE)).requires_grad_(True).to(DEVICE)
print(print(sim.end_position(sim.rollout(z0, T))))
m_adam, v_adam = torch.zeros(int(n_h), int(n_joints), device=DEVICE), torch.zeros(int(n_h), int(n_joints), device=DEVICE)
t_adam = 1.0
for epoch in range(int(0), int(epochs)):
    G = compute_grad(L, T)
    G[:, int(fingers):int(n_joints)] = 0.0
    m_adam = ((β_1 * m_adam) + ((1.0 - β_1) * G))
    v_adam = ((β_2 * v_adam) + ((1.0 - β_2) * (G ** 2)))
    m_hat = (m_adam / (1.0 - (β_1 ** t_adam)))
    v_hat = (v_adam / (1.0 - (β_2 ** t_adam)))
    T = (T - ((lr * m_hat) / (torch.sqrt(v_hat if isinstance(v_hat, torch.Tensor) else torch.tensor(float(v_hat))) + ε)))
    t_adam = (t_adam + 1.0)
    print(sim.loss(sim.rollout(z0, T)))