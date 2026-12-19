import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def one_hot(numbers, table):
    n = int(numbers.shape[0])
    s = int(table.shape[0])
    encoding = torch.zeros(int(n), int(s), device=DEVICE)
    for atom in range(int(0), int(n)):
        for species in range(int(0), int(s)):
            if numbers[int(atom)] == table[int(species)]:
                encoding[int(atom), int(species)] = 1.0
    return encoding

def neighbor_search(positions, cell, cutoff, images):
    n = int(positions.shape[0])
    offset = ((images - 1.0) / 2.0)
    max_edges = ((((n * n) * images) * images) * images)
    edges = torch.zeros(int(max_edges), int(5), device=DEVICE)
    edge = 0
    for center in range(int(0), int(n)):
        for neighbor in range(int(0), int(n)):
            for i in range(int(0), int(images)):
                for j in range(int(0), int(images)):
                    for k in range(int(0), int(images)):
                        shift = ((((i - offset) * cell[int(0)]) + ((j - offset) * cell[int(1)])) + ((k - offset) * cell[int(2)]))
                        distance = torch.sqrt(torch.sum((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2) if isinstance((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2), torch.Tensor) else torch.tensor(float((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2)))) if isinstance(torch.sum((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2) if isinstance((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2), torch.Tensor) else torch.tensor(float((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2)))), torch.Tensor) else torch.tensor(float(torch.sum((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2) if isinstance((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2), torch.Tensor) else torch.tensor(float((((positions[int(neighbor)] + shift) - positions[int(center)]) ** 2)))))))
                        if distance > 0.0:
                            if distance < cutoff:
                                edges[int(edge), int(0)] = center
                                edges[int(edge), int(1)] = neighbor
                                edges[int(edge), int(2):int(5)] = shift
                                edge = edge + 1
    return edges[int(0):int(edge)]

def edge_selector(edges, column, num_atoms):
    e = int(edges.shape[0])
    selector = torch.zeros(int(e), int(num_atoms), device=DEVICE)
    for edge in range(int(0), int(e)):
        selector[int(edge), int(edges[int(edge), int(column)])] = 1.0
    return selector

def edge_vectors(positions, edge_shifts, center_sel, neighbor_sel):
    return (((neighbor_sel @ positions) + edge_shifts) - (center_sel @ positions))

def edge_lengths(vectors):
    return torch.sqrt(((vectors * vectors) @ ones3) if isinstance(((vectors * vectors) @ ones3), torch.Tensor) else torch.tensor(float(((vectors * vectors) @ ones3))))

def node_embedding(node_attrs, w, n=None, s=None, num_embed=None):
    if n is None:
        n = int(node_attrs.shape[0])
    if s is None:
        s = int(node_attrs.shape[1])
    if num_embed is None:
        num_embed = int(w.shape[1])
    return torch.matmul(node_attrs, w)

def polynomial_cutoff(x):
    c = (((x + 1.0) - torch.abs((x - 1.0) if isinstance((x - 1.0), torch.Tensor) else torch.tensor(float((x - 1.0))))) / 2.0)
    return (((1.0 - ((((p_env + 1.0) * (p_env + 2.0)) / 2.0) * (c ** p_env))) + ((p_env * (p_env + 2.0)) * (c ** (p_env + 1.0)))) - (((p_env * (p_env + 1.0)) / 2.0) * (c ** (p_env + 2.0))))

def radial_embedding(lengths):
    x = (lengths / r_max)
    y = (x @ bessel_weights)
    scale = (x @ ones_bessel)
    envelope = (polynomial_cutoff(x) @ ones_bessel)
    return (((((torch.sin((π * y) if isinstance((π * y), torch.Tensor) else torch.tensor(float((π * y)))) / (π * scale)) * envelope) * 2.0) * π) / (r_max * r_max))

def Y1(vectors, lengths):
    return ((torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0))) * vectors) / (lengths @ ones1x3))

def silu(x):
    return ((silu_norm * x) / (1.0 + torch.exp((-x) if isinstance((-x), torch.Tensor) else torch.tensor(float((-x))))))

def conv_a(s, center_sel, neighbor_sel, tp_weights, unit):
    n = int(s.shape[0])
    num_embed = int(s.shape[1])
    agg = torch.zeros(int(4), int(n), int(num_embed), device=DEVICE)
    gathered = (neighbor_sel @ s)
    agg[int(0)] = (torch.transpose(center_sel, 0, 1) @ (gathered * tp_weights[:, int(0):int(num_embed)]))
    for m in range(int(0), int(3)):
        agg[int((1 + m))] = (torch.transpose(center_sel, 0, 1) @ ((gathered * tp_weights[:, int(num_embed):int((2 * num_embed))]) * (unit[:, int(m):int((m + 1))] @ ones_embed)))
    return agg

def gate_scalars(agg, w2s):
    num_embed = int(agg.shape[2])
    return silu(((agg[int(0)] @ w2s[:, int(0):int(num_scalars)]) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))))

def gate_vectors(agg, w2s, w2v):
    n = int(agg.shape[1])
    num_embed = int(agg.shape[2])
    num_vectors = int(w2v.shape[1])
    gates = silu(((agg[int(0)] @ w2s[:, int(num_scalars):int((num_scalars + num_vectors))]) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))))
    vec = torch.zeros(int(3), int(n), int(num_vectors), device=DEVICE)
    for m in range(int(0), int(3)):
        vec[int(m)] = (((agg[int((1 + m))] @ w2v) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))) * gates)
    return vec

def linear_b_scalars(f0):
    return (linear_b_s(f0) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))

def linear_b_vectors(f1):
    n = int(f1.shape[1])
    num_vectors = int(f1.shape[2])
    out = torch.zeros(int(3), int(n), int(num_vectors), device=DEVICE)
    for m in range(int(0), int(3)):
        out[int(m)] = (linear_b_v(f1[int(m)]) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))
    return out

def conv_b(s0, s1, center_sel, neighbor_sel, tp_weights, unit):
    n = int(s0.shape[0])
    num_scalars = int(s0.shape[1])
    num_vectors = int(s1.shape[2])
    e = int(center_sel.shape[0])
    dot = torch.zeros(int(e), int(num_vectors), device=DEVICE)
    for m in range(int(0), int(3)):
        dot = (dot + ((neighbor_sel @ s1[int(m)]) * (unit[:, int(m):int((m + 1))] @ ones_vectors)))
    agg = torch.zeros(int(n), int((num_scalars + num_vectors)), device=DEVICE)
    agg[:, int(0):int(num_scalars)] = (torch.transpose(center_sel, 0, 1) @ ((neighbor_sel @ s0) * tp_weights[:, int(0):int(num_scalars)]))
    agg[:, int(num_scalars):int((num_scalars + num_vectors))] = (torch.transpose(center_sel, 0, 1) @ ((dot / torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0)))) * tp_weights[:, int(num_scalars):int((num_scalars + num_vectors))]))
    return agg

def self_connection(f0, h, w):
    n = int(f0.shape[0])
    num_scalars = int(f0.shape[1])
    num_embed = int(h.shape[1])
    sc = torch.zeros(int(n), int(num_scalars), device=DEVICE)
    for v in range(int(0), int(num_embed)):
        sc = (sc + (((h[:, int(v):int((v + 1))] @ ones_scalars) * (f0 @ w[int(v)])) / torch.sqrt((num_scalars * num_embed) if isinstance((num_scalars * num_embed), torch.Tensor) else torch.tensor(float((num_scalars * num_embed))))))
    return sc

def readout(hidden, w):
    num_scalars = int(hidden.shape[1])
    return ((hidden @ w) / torch.sqrt(num_scalars if isinstance(num_scalars, torch.Tensor) else torch.tensor(float(num_scalars))))

def zbl_pair_energies(z_nodes, center_sel, neighbor_sel, lengths):
    zi = (center_sel @ z_nodes)
    zj = (neighbor_sel @ z_nodes)
    x = ((((zi ** 0.23) + (zj ** 0.23)) * lengths) / 0.4685)
    psi = ((((0.02817 * torch.exp(((-0.20162) * x) if isinstance(((-0.20162) * x), torch.Tensor) else torch.tensor(float(((-0.20162) * x))))) + (0.28022 * torch.exp(((-0.4029) * x) if isinstance(((-0.4029) * x), torch.Tensor) else torch.tensor(float(((-0.4029) * x)))))) + (0.50986 * torch.exp(((-0.94229) * x) if isinstance(((-0.94229) * x), torch.Tensor) else torch.tensor(float(((-0.94229) * x)))))) + (0.18175 * torch.exp(((-3.1998) * x) if isinstance(((-3.1998) * x), torch.Tensor) else torch.tensor(float(((-3.1998) * x))))))
    return ((((((0.5 * 14.399645) * zi) * zj) / lengths) * psi) * polynomial_cutoff((lengths / r_max)))

def scale_and_shift(node_energies, node_attrs, scales, shifts):
    return ((node_energies * (node_attrs @ scales)) + (node_attrs @ shifts))

def block_diagonal(single, copies):
    e = int(single.shape[0])
    n = int(single.shape[1])
    blocks = torch.zeros(int((copies * e)), int((copies * n)), device=DEVICE)
    for copy in range(int(0), int(copies)):
        blocks[int((copy * e)):int(((copy + 1) * e)), int((copy * n)):int(((copy + 1) * n))] = single
    return blocks

def stack_rows(single, copies):
    e = int(single.shape[0])
    c = int(single.shape[1])
    stacked = torch.zeros(int((copies * e)), int(c), device=DEVICE)
    for copy in range(int(0), int(copies)):
        stacked[int((copy * e)):int(((copy + 1) * e))] = single
    return stacked

def batch_pool(copies, num_atoms):
    pool = torch.zeros(int(copies), int((copies * num_atoms)), device=DEVICE)
    for copy in range(int(0), int(copies)):
        pool[int(copy), int((copy * num_atoms)):int(((copy + 1) * num_atoms))] = 1.0
    return pool

# === Classes ===
class MLP(nn.Module):
    def __init__(self, w1, w2):
        super().__init__()
        self.w1 = nn.Parameter(torch.as_tensor(w1))
        self.w2 = nn.Parameter(torch.as_tensor(w2))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        input_dim = int(x.shape[1])
        hidden_dim = int(self.w1.shape[1])
        x = torch.as_tensor(x, device=DEVICE).float()
        hidden = ((x @ self.w1) / torch.sqrt(input_dim if isinstance(input_dim, torch.Tensor) else torch.tensor(float(input_dim))))
        return (((hidden / (1.0 + torch.exp((-hidden) if isinstance((-hidden), torch.Tensor) else torch.tensor(float((-hidden)))))) @ self.w2) * torch.sqrt((2.0 / hidden_dim) if isinstance((2.0 / hidden_dim), torch.Tensor) else torch.tensor(float((2.0 / hidden_dim)))))

class Linear(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(torch.as_tensor(w))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        input_dim = int(x.shape[1])
        x = torch.as_tensor(x, device=DEVICE).float()
        return ((x @ self.w) / torch.sqrt(input_dim if isinstance(input_dim, torch.Tensor) else torch.tensor(float(input_dim))))

class NequIP(nn.Module):
    def __init__(self, w_embed, w_lin2_s_a, w_lin2_v_a, w_sc_b, w_readout, shifts):
        super().__init__()
        self.w_embed = nn.Parameter(torch.as_tensor(w_embed))
        self.w_lin2_s_a = nn.Parameter(torch.as_tensor(w_lin2_s_a))
        self.w_lin2_v_a = nn.Parameter(torch.as_tensor(w_lin2_v_a))
        self.w_sc_b = nn.Parameter(torch.as_tensor(w_sc_b))
        self.w_readout = nn.Parameter(torch.as_tensor(w_readout))
        self.shifts = nn.Parameter(torch.as_tensor(shifts))
        self.learnable_params = list(self.parameters())

    def forward(self, positions, node_attrs, edge_shifts, center_sel, neighbor_sel, pool):
        this = self
        positions = torch.as_tensor(positions, device=DEVICE).float()
        node_attrs = torch.as_tensor(node_attrs, device=DEVICE).float()
        edge_shifts = torch.as_tensor(edge_shifts, device=DEVICE).float()
        center_sel = torch.as_tensor(center_sel, device=DEVICE).float()
        neighbor_sel = torch.as_tensor(neighbor_sel, device=DEVICE).float()
        pool = torch.as_tensor(pool, device=DEVICE).float()
        vectors = edge_vectors(positions, edge_shifts, center_sel, neighbor_sel)
        lengths = edge_lengths(vectors)
        edge_feats, unit = radial_embedding(lengths), Y1(vectors, lengths)
        h = node_embedding(node_attrs, self.w_embed)
        s0 = (linear_a(h) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))
        tp_weights_a = radial_mlp_a(edge_feats)
        agg_a = conv_a(s0, center_sel, neighbor_sel, tp_weights_a, unit)
        f0, f1 = gate_scalars(agg_a, self.w_lin2_s_a), gate_vectors(agg_a, self.w_lin2_s_a, self.w_lin2_v_a)
        t0, t1 = linear_b_scalars(f0), linear_b_vectors(f1)
        tp_weights_b = radial_mlp_b(edge_feats)
        agg_b = conv_b(t0, t1, center_sel, neighbor_sel, tp_weights_b, unit)
        out = (linear_out(agg_b) + self_connection(f0, h, self.w_sc_b))
        hidden = silu(out)
        node_energies = readout(hidden, self.w_readout)
        atom_energies = scale_and_shift(node_energies, node_attrs, scales, self.shifts)
        pair_energies = zbl_pair_energies((node_attrs @ z_column), center_sel, neighbor_sel, lengths)
        return (pool @ (atom_energies + (torch.transpose(center_sel, 0, 1) @ pair_energies)))

    def fit_energy_offset(self):
        this = self
        total = 0.0
        for batch in range(int(0), int((num_train / batch_size))):
            first = (batch * batch_size)
            energy = self(train_positions[int((first * molecule_size)):int(((first + batch_size) * molecule_size))], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
            total = (total + detach((torch.sum(energy[:, int(0)] if isinstance(energy[:, int(0)], torch.Tensor) else torch.tensor(float(energy[:, int(0)]))) - torch.sum(train_energies[int(first):int((first + batch_size))] if isinstance(train_energies[int(first):int((first + batch_size))], torch.Tensor) else torch.tensor(float(train_energies[int(first):int((first + batch_size))]))))))
        δ = (total / (num_train * molecule_size))
        with torch.no_grad():
            self.shifts.copy_((self.shifts - δ))
        return δ

    def batch_loss(self, positions, energies_ref, forces_ref):
        this = self
        positions = torch.as_tensor(positions, device=DEVICE).float().requires_grad_(True)
        energies_ref = torch.as_tensor(energies_ref, device=DEVICE).float()
        forces_ref = torch.as_tensor(forces_ref, device=DEVICE).float()
        energy = self(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
        total = torch.sum(energy[:, int(0)] if isinstance(energy[:, int(0)], torch.Tensor) else torch.tensor(float(energy[:, int(0)])))
        forces = (-compute_grad(total, positions))
        energy_error = ((energy[:, int(0)] - energies_ref) / molecule_size)
        force_error = (forces - forces_ref)
        return (((energy_weight * torch.sum((energy_error * energy_error) if isinstance((energy_error * energy_error), torch.Tensor) else torch.tensor(float((energy_error * energy_error))))) / batch_size) + ((force_weight * torch.sum((force_error * force_error) if isinstance((force_error * force_error), torch.Tensor) else torch.tensor(float((force_error * force_error))))) / ((3.0 * molecule_size) * batch_size)))

    def train(self, epochs, lr):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).float()
        loss = 0.0
        for epoch in range(int(0), int(epochs)):
            for batch in range(int(0), int((num_train / batch_size))):
                first = (batch * batch_size)
                positions_i, forces_i = train_positions[int((first * molecule_size)):int(((first + batch_size) * molecule_size))], train_forces[int((first * molecule_size)):int(((first + batch_size) * molecule_size))]
                loss = self.batch_loss(positions_i, train_energies[int(first):int((first + batch_size))], forces_i)
                learnable_grads = compute_grad(loss, self.learnable_params)
                self.update_params(lr, learnable_grads)
            print(loss)
        return loss

    def update_params(self, lr, learnable_grads):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).float()
        with torch.no_grad():
            self.w_readout.copy_((self.w_readout - (lr * learnable_grads[int(4)])))
        with torch.no_grad():
            self.shifts.copy_((self.shifts - (lr * learnable_grads[int(5)])))

    def energy_mae(self, unit):
        this = self
        unit = torch.as_tensor(unit, device=DEVICE).float()
        total = 0.0
        for batch in range(int(0), int((num_test / batch_size))):
            first = (batch * batch_size)
            energy = self(test_positions[int((first * molecule_size)):int(((first + batch_size) * molecule_size))], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
            total = (total + detach(torch.sum(torch.abs((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]) if isinstance((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]), torch.Tensor) else torch.tensor(float((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))])))) if isinstance(torch.abs((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]) if isinstance((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]), torch.Tensor) else torch.tensor(float((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))])))), torch.Tensor) else torch.tensor(float(torch.abs((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]) if isinstance((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))]), torch.Tensor) else torch.tensor(float((energy[:, int(0)] - test_energies[int(first):int((first + batch_size))])))))))))
        return ((unit * total) / num_test)

    def test_force_error(self, positions, forces_ref):
        this = self
        positions = torch.as_tensor(positions, device=DEVICE).float().requires_grad_(True)
        forces_ref = torch.as_tensor(forces_ref, device=DEVICE).float()
        energy = self(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
        total = torch.sum(energy[:, int(0)] if isinstance(energy[:, int(0)], torch.Tensor) else torch.tensor(float(energy[:, int(0)])))
        forces = (-compute_grad(total, positions))
        return torch.sum(torch.abs((forces - forces_ref) if isinstance((forces - forces_ref), torch.Tensor) else torch.tensor(float((forces - forces_ref)))) if isinstance(torch.abs((forces - forces_ref) if isinstance((forces - forces_ref), torch.Tensor) else torch.tensor(float((forces - forces_ref)))), torch.Tensor) else torch.tensor(float(torch.abs((forces - forces_ref) if isinstance((forces - forces_ref), torch.Tensor) else torch.tensor(float((forces - forces_ref)))))))

    def force_mae(self, unit):
        this = self
        unit = torch.as_tensor(unit, device=DEVICE).float()
        total = 0.0
        for batch in range(int(0), int((num_test / batch_size))):
            first = (batch * batch_size)
            positions_i, forces_i = test_positions[int((first * molecule_size)):int(((first + batch_size) * molecule_size))], test_forces[int((first * molecule_size)):int(((first + batch_size) * molecule_size))]
            error = self.test_force_error(positions_i, forces_i)
            total = (total + detach(error))
        return ((unit * total) / ((num_test * 3.0) * molecule_size))

# === Program ===
num_species = 89
z_table = torch.stack([(i + 1.0) for _fi_i in range(int(num_species)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
r_max = 4.5
ones3 = torch.exp(torch.zeros(int(3), int(1), device=DEVICE) if isinstance(torch.zeros(int(3), int(1), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(3), int(1), device=DEVICE))))
num_embed = 32
w_embed = torch.zeros(int(num_species), int(num_embed), device=DEVICE)
num_bessel = 8
p_env = 5.0
π = 3.141592653589793
bessel_weights = torch.zeros(int(1), int(num_bessel), device=DEVICE)
ones_bessel = torch.exp(torch.zeros(int(1), int(num_bessel), device=DEVICE) if isinstance(torch.zeros(int(1), int(num_bessel), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(num_bessel), device=DEVICE))))
ones1x3 = torch.exp(torch.zeros(int(1), int(3), device=DEVICE) if isinstance(torch.zeros(int(1), int(3), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(3), device=DEVICE))))
avg_num_neighbors = 20.0
num_scalars = 128
num_vectors = 64
radial_hidden = 128
silu_norm = 1.679176792
w_rad1_a = torch.zeros(int(num_bessel), int(radial_hidden), device=DEVICE)
w_rad2_a = torch.zeros(int(radial_hidden), int((2 * num_embed)), device=DEVICE)
w_rad1_b = torch.zeros(int(num_bessel), int(radial_hidden), device=DEVICE)
w_rad2_b = torch.zeros(int(radial_hidden), int((num_scalars + num_vectors)), device=DEVICE)
radial_mlp_a = MLP(w_rad1_a, w_rad2_a).to(DEVICE)
radial_mlp_b = MLP(w_rad1_b, w_rad2_b).to(DEVICE)
w_lin1_a = torch.zeros(int(num_embed), int(num_embed), device=DEVICE)
linear_a = Linear(w_lin1_a).to(DEVICE)
ones_embed = torch.exp(torch.zeros(int(1), int(num_embed), device=DEVICE) if isinstance(torch.zeros(int(1), int(num_embed), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(num_embed), device=DEVICE))))
w_lin2_s_a = torch.zeros(int(num_embed), int((num_scalars + num_vectors)), device=DEVICE)
w_lin2_v_a = torch.zeros(int(num_embed), int(num_vectors), device=DEVICE)
w_lin1_s_b = torch.zeros(int(num_scalars), int(num_scalars), device=DEVICE)
w_lin1_v_b = torch.zeros(int(num_vectors), int(num_vectors), device=DEVICE)
linear_b_s = Linear(w_lin1_s_b).to(DEVICE)
linear_b_v = Linear(w_lin1_v_b).to(DEVICE)
ones_vectors = torch.exp(torch.zeros(int(1), int(num_vectors), device=DEVICE) if isinstance(torch.zeros(int(1), int(num_vectors), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(num_vectors), device=DEVICE))))
w_lin2_b = torch.zeros(int((num_scalars + num_vectors)), int(num_scalars), device=DEVICE)
linear_out = Linear(w_lin2_b).to(DEVICE)
w_sc_b = torch.zeros(int(num_embed), int(num_scalars), int(num_scalars), device=DEVICE)
ones_scalars = torch.exp(torch.zeros(int(1), int(num_scalars), device=DEVICE) if isinstance(torch.zeros(int(1), int(num_scalars), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(num_scalars), device=DEVICE))))
w_readout = torch.zeros(int(num_scalars), int(1), device=DEVICE)
z_column = torch.zeros(int(num_species), int(1), device=DEVICE)
shifts = torch.zeros(int(num_species), int(1), device=DEVICE)
scales = torch.exp(torch.zeros(int(num_species), int(1), device=DEVICE) if isinstance(torch.zeros(int(num_species), int(1), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(num_species), int(1), device=DEVICE))))
num_train = 2
num_test = 2
batch_size = 2
molecule_size = 9
ethanol_positions = torch.tensor([[(-0.0), 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.3, 0.1], [(-0.4), (-1.0), 0.3], [(-0.4), 0.5, 0.9], [(-0.3), 0.6, (-0.9)], [1.9, (-0.5), 0.9], [1.9, (-0.6), (-0.8)], [2.9, 1.3, 0.1]], device=DEVICE)
ethanol_numbers = torch.tensor([6.0, 6.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=DEVICE)
train_positions = torch.cat([ethanol_positions, ethanol_positions])
train_energies = torch.zeros(int(2), device=DEVICE)
train_forces = torch.zeros(int(18), int(3), device=DEVICE)
test_positions = torch.cat([ethanol_positions, ethanol_positions])
test_energies = torch.zeros(int(2), device=DEVICE)
test_forces = torch.zeros(int(18), int(3), device=DEVICE)
molecule_cell = torch.zeros(int(3), int(3), device=DEVICE)
energy_weight = 1.0
force_weight = 1.0
ethanol_edges = neighbor_search(train_positions[int(0):int(molecule_size)], molecule_cell, r_max, 1)
ethanol_attrs = one_hot(ethanol_numbers, z_table)
ethanol_center_sel = edge_selector(ethanol_edges, 0, molecule_size)
ethanol_neighbor_sel = edge_selector(ethanol_edges, 1, molecule_size)
batch_attrs = stack_rows(ethanol_attrs, batch_size)
batch_shifts = stack_rows(ethanol_edges[:, int(2):int(5)], batch_size)
batch_center_sel = block_diagonal(ethanol_center_sel, batch_size)
batch_neighbor_sel = block_diagonal(ethanol_neighbor_sel, batch_size)
batch_pool_matrix = batch_pool(batch_size, molecule_size)
num_crystal_atoms = 2
crystal_positions = torch.as_tensor(torch.tensor([[0.05, (-0.03), 0.02], [2.78, 2.84, 2.88]], device=DEVICE)).requires_grad_(True).to(DEVICE)
crystal_numbers = torch.tensor([11.0, 17.0], device=DEVICE)
crystal_cell = torch.tensor([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], device=DEVICE)
crystal_edges = neighbor_search(crystal_positions, crystal_cell, r_max, 5)
crystal_attrs = one_hot(crystal_numbers, z_table)
crystal_center_sel = edge_selector(crystal_edges, 0, num_crystal_atoms)
crystal_neighbor_sel = edge_selector(crystal_edges, 1, num_crystal_atoms)
crystal_pool = torch.tensor([[1.0, 1.0]], device=DEVICE)
reference_energy = (-6.762415564745214)
reference_forces = torch.tensor([[(-0.13572571046112764), 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, (-0.07270036029512673), (-0.0578164905882666)]], device=DEVICE)
model = NequIP(w_embed, w_lin2_s_a, w_lin2_v_a, w_sc_b, w_readout, shifts).to(DEVICE)
crystal_energies = model(crystal_positions, crystal_attrs, crystal_edges[:, int(2):int(5)], crystal_center_sel, crystal_neighbor_sel, crystal_pool)
crystal_energy = crystal_energies[int(0), int(0)]
crystal_forces = (-compute_grad(crystal_energy, crystal_positions))
print(print(crystal_energy))
print(print(reference_energy))
print(print(crystal_forces))
print(print(reference_forces))
ev_to_mev = 1000.0
mae_before_e = model.energy_mae(ev_to_mev)
mae_before_f = model.force_mae(ev_to_mev)
print(print(mae_before_e))
print(print(mae_before_f))
δ = model.fit_energy_offset()
print(print(δ))
print(print(model.energy_mae(ev_to_mev)))
print(print(model.force_mae(ev_to_mev)))
lr = 0.001
epochs = 1
final_loss = model.train(epochs, lr)
print(print(final_loss))
print(print(model.energy_mae(ev_to_mev)))
print(print(model.force_mae(ev_to_mev)))