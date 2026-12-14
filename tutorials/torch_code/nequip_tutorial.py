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
    shift = torch.zeros(int(3), device=DEVICE)
    distance = 0.0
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

def node_embedding(node_attrs, w, n=None, s=None):
    if n is None:
        n = int(node_attrs.shape[0])
    if s is None:
        s = int(node_attrs.shape[1])
    return torch.matmul(node_attrs, w)

def polynomial_cutoff(x):
    c = (((x + 1.0) - torch.abs((x - 1.0) if isinstance((x - 1.0), torch.Tensor) else torch.tensor(float((x - 1.0))))) / 2.0)
    return (((1.0 - ((((p_env + 1.0) * (p_env + 2.0)) / 2.0) * (c ** p_env))) + ((p_env * (p_env + 2.0)) * (c ** (p_env + 1.0)))) - (((p_env * (p_env + 1.0)) / 2.0) * (c ** (p_env + 2.0))))

def radial_embedding(lengths):
    x = (lengths / r_max)
    y = (x @ bessel_weights)
    scale = (x @ ones1x8)
    envelope = (polynomial_cutoff(x) @ ones1x8)
    return (((((torch.sin((π * y) if isinstance((π * y), torch.Tensor) else torch.tensor(float((π * y)))) / (π * scale)) * envelope) * 2.0) * π) / (r_max * r_max))

def Y1(vectors, lengths):
    return ((torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0))) * vectors) / (lengths @ ones1x3))

def silu(x):
    return ((silu_norm * x) / (1.0 + torch.exp((-x) if isinstance((-x), torch.Tensor) else torch.tensor(float((-x))))))

def radial_mlp_a(edge_feats, w1, w2):
    hidden = ((edge_feats @ w1) / torch.sqrt(num_bessel if isinstance(num_bessel, torch.Tensor) else torch.tensor(float(num_bessel))))
    return (((hidden / (1.0 + torch.exp((-hidden) if isinstance((-hidden), torch.Tensor) else torch.tensor(float((-hidden)))))) @ w2) * torch.sqrt((2.0 / radial_hidden) if isinstance((2.0 / radial_hidden), torch.Tensor) else torch.tensor(float((2.0 / radial_hidden)))))

def radial_mlp_b(edge_feats, w1, w2):
    hidden = ((edge_feats @ w1) / torch.sqrt(num_bessel if isinstance(num_bessel, torch.Tensor) else torch.tensor(float(num_bessel))))
    return (((hidden / (1.0 + torch.exp((-hidden) if isinstance((-hidden), torch.Tensor) else torch.tensor(float((-hidden)))))) @ w2) * torch.sqrt((2.0 / radial_hidden) if isinstance((2.0 / radial_hidden), torch.Tensor) else torch.tensor(float((2.0 / radial_hidden)))))

def linear_a(h, w):
    return (((h @ w) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))

def conv_a(s, center_sel, neighbor_sel, tp_weights, unit):
    n = int(s.shape[0])
    agg = torch.zeros(int(4), int(n), int(32), device=DEVICE)
    gathered = (neighbor_sel @ s)
    agg[int(0)] = (torch.transpose(center_sel, 0, 1) @ (gathered * tp_weights[:, int(0):int(32)]))
    for m in range(int(0), int(3)):
        agg[int((1 + m))] = (torch.transpose(center_sel, 0, 1) @ ((gathered * tp_weights[:, int(32):int(64)]) * (unit[:, int(m):int((m + 1))] @ ones1x32)))
    return agg

def gate_scalars(agg, w2s):
    return silu(((agg[int(0)] @ w2s[:, int(0):int(128)]) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))))

def gate_vectors(agg, w2s, w2v):
    n = int(agg.shape[1])
    gates = silu(((agg[int(0)] @ w2s[:, int(128):int(192)]) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))))
    vec = torch.zeros(int(3), int(n), int(64), device=DEVICE)
    for m in range(int(0), int(3)):
        vec[int(m)] = (((agg[int((1 + m))] @ w2v) / torch.sqrt(num_embed if isinstance(num_embed, torch.Tensor) else torch.tensor(float(num_embed)))) * gates)
    return vec

def linear_b_scalars(f0, w):
    return (((f0 @ w) / torch.sqrt(num_scalars if isinstance(num_scalars, torch.Tensor) else torch.tensor(float(num_scalars)))) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))

def linear_b_vectors(f1, w):
    n = int(f1.shape[1])
    out = torch.zeros(int(3), int(n), int(64), device=DEVICE)
    for m in range(int(0), int(3)):
        out[int(m)] = (((f1[int(m)] @ w) / torch.sqrt(num_vectors if isinstance(num_vectors, torch.Tensor) else torch.tensor(float(num_vectors)))) / torch.sqrt(avg_num_neighbors if isinstance(avg_num_neighbors, torch.Tensor) else torch.tensor(float(avg_num_neighbors))))
    return out

def conv_b(s0, s1, center_sel, neighbor_sel, tp_weights, unit):
    n = int(s0.shape[0])
    e = int(center_sel.shape[0])
    dot = torch.zeros(int(e), int(64), device=DEVICE)
    for m in range(int(0), int(3)):
        dot = (dot + ((neighbor_sel @ s1[int(m)]) * (unit[:, int(m):int((m + 1))] @ ones1x64)))
    agg = torch.zeros(int(n), int(192), device=DEVICE)
    agg[:, int(0):int(128)] = (torch.transpose(center_sel, 0, 1) @ ((neighbor_sel @ s0) * tp_weights[:, int(0):int(128)]))
    agg[:, int(128):int(192)] = (torch.transpose(center_sel, 0, 1) @ ((dot / torch.sqrt(3.0 if isinstance(3.0, torch.Tensor) else torch.tensor(float(3.0)))) * tp_weights[:, int(128):int(192)]))
    return agg

def linear_out(agg, w):
    return ((agg @ w) / torch.sqrt(192.0 if isinstance(192.0, torch.Tensor) else torch.tensor(float(192.0))))

def self_connection(f0, h, w):
    n = int(f0.shape[0])
    sc = torch.zeros(int(n), int(128), device=DEVICE)
    for v in range(int(0), int(32)):
        sc = (sc + (((h[:, int(v):int((v + 1))] @ ones1x128) * (f0 @ w[int(v)])) / torch.sqrt(4096.0 if isinstance(4096.0, torch.Tensor) else torch.tensor(float(4096.0)))))
    return sc

def readout(hidden, w):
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
class NequIP(nn.Module):
    def __init__(self, w_embed, w_lin1_a, w_rad1_a, w_rad2_a, w_lin2_s_a, w_lin2_v_a, w_lin1_s_b, w_lin1_v_b, w_rad1_b, w_rad2_b, w_lin2_b, w_sc_b, w_readout, shifts):
        super().__init__()
        self.w_embed = nn.Parameter(torch.as_tensor(w_embed))
        self.w_lin1_a = nn.Parameter(torch.as_tensor(w_lin1_a))
        self.w_rad1_a = nn.Parameter(torch.as_tensor(w_rad1_a))
        self.w_rad2_a = nn.Parameter(torch.as_tensor(w_rad2_a))
        self.w_lin2_s_a = nn.Parameter(torch.as_tensor(w_lin2_s_a))
        self.w_lin2_v_a = nn.Parameter(torch.as_tensor(w_lin2_v_a))
        self.w_lin1_s_b = nn.Parameter(torch.as_tensor(w_lin1_s_b))
        self.w_lin1_v_b = nn.Parameter(torch.as_tensor(w_lin1_v_b))
        self.w_rad1_b = nn.Parameter(torch.as_tensor(w_rad1_b))
        self.w_rad2_b = nn.Parameter(torch.as_tensor(w_rad2_b))
        self.w_lin2_b = nn.Parameter(torch.as_tensor(w_lin2_b))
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
        s0 = linear_a(h, self.w_lin1_a)
        tp_weights_a = radial_mlp_a(edge_feats, self.w_rad1_a, self.w_rad2_a)
        agg_a = conv_a(s0, center_sel, neighbor_sel, tp_weights_a, unit)
        f0, f1 = gate_scalars(agg_a, self.w_lin2_s_a), gate_vectors(agg_a, self.w_lin2_s_a, self.w_lin2_v_a)
        t0, t1 = linear_b_scalars(f0, self.w_lin1_s_b), linear_b_vectors(f1, self.w_lin1_v_b)
        tp_weights_b = radial_mlp_b(edge_feats, self.w_rad1_b, self.w_rad2_b)
        agg_b = conv_b(t0, t1, center_sel, neighbor_sel, tp_weights_b, unit)
        out = (linear_out(agg_b, self.w_lin2_b) + self_connection(f0, h, self.w_sc_b))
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
        delta = (total / (num_train * molecule_size))
        with torch.no_grad():
            self.shifts.copy_((self.shifts - delta))
        return delta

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
            self.w_readout.copy_((self.w_readout - (lr * learnable_grads[int(12)])))
        with torch.no_grad():
            self.shifts.copy_((self.shifts - (lr * learnable_grads[int(13)])))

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
z_table = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0], device=DEVICE)
r_max = 4.5
ones3 = torch.exp(torch.zeros(int(3), int(1), device=DEVICE) if isinstance(torch.zeros(int(3), int(1), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(3), int(1), device=DEVICE))))
num_embed = 32
w_embed = torch.zeros(int(89), int(32), device=DEVICE)
num_bessel = 8
p_env = 5.0
π = 3.141592653589793
bessel_weights = torch.zeros(int(1), int(8), device=DEVICE)
ones1x8 = torch.exp(torch.zeros(int(1), int(8), device=DEVICE) if isinstance(torch.zeros(int(1), int(8), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(8), device=DEVICE))))
ones1x3 = torch.exp(torch.zeros(int(1), int(3), device=DEVICE) if isinstance(torch.zeros(int(1), int(3), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(3), device=DEVICE))))
avg_num_neighbors = 20.0
num_scalars = 128
num_vectors = 64
radial_hidden = 128
silu_norm = 1.679176792
w_rad1_a = torch.zeros(int(8), int(128), device=DEVICE)
w_rad2_a = torch.zeros(int(128), int(64), device=DEVICE)
w_rad1_b = torch.zeros(int(8), int(128), device=DEVICE)
w_rad2_b = torch.zeros(int(128), int(192), device=DEVICE)
w_lin1_a = torch.zeros(int(32), int(32), device=DEVICE)
ones1x32 = torch.exp(torch.zeros(int(1), int(32), device=DEVICE) if isinstance(torch.zeros(int(1), int(32), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(32), device=DEVICE))))
w_lin2_s_a = torch.zeros(int(32), int(192), device=DEVICE)
w_lin2_v_a = torch.zeros(int(32), int(64), device=DEVICE)
w_lin1_s_b = torch.zeros(int(128), int(128), device=DEVICE)
w_lin1_v_b = torch.zeros(int(64), int(64), device=DEVICE)
ones1x64 = torch.exp(torch.zeros(int(1), int(64), device=DEVICE) if isinstance(torch.zeros(int(1), int(64), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(64), device=DEVICE))))
w_lin2_b = torch.zeros(int(192), int(128), device=DEVICE)
w_sc_b = torch.zeros(int(32), int(128), int(128), device=DEVICE)
ones1x128 = torch.exp(torch.zeros(int(1), int(128), device=DEVICE) if isinstance(torch.zeros(int(1), int(128), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(1), int(128), device=DEVICE))))
w_readout = torch.zeros(int(128), int(1), device=DEVICE)
z_column = torch.zeros(int(89), int(1), device=DEVICE)
shifts = torch.zeros(int(89), int(1), device=DEVICE)
scales = torch.exp(torch.zeros(int(89), int(1), device=DEVICE) if isinstance(torch.zeros(int(89), int(1), device=DEVICE), torch.Tensor) else torch.tensor(float(torch.zeros(int(89), int(1), device=DEVICE))))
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
crystal_positions = torch.as_tensor(torch.tensor([[0.05, (-0.03), 0.02], [2.78, 2.84, 2.88]], device=DEVICE)).requires_grad_(True).to(DEVICE)
crystal_numbers = torch.tensor([11.0, 17.0], device=DEVICE)
crystal_cell = torch.tensor([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], device=DEVICE)
crystal_edges = neighbor_search(crystal_positions, crystal_cell, r_max, 5)
crystal_attrs = one_hot(crystal_numbers, z_table)
crystal_center_sel = edge_selector(crystal_edges, 0, 2)
crystal_neighbor_sel = edge_selector(crystal_edges, 1, 2)
crystal_pool = torch.tensor([[1.0, 1.0]], device=DEVICE)
reference_energy = (-6.762415564745214)
reference_forces = torch.tensor([[(-0.13572571046112764), 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, (-0.07270036029512673), (-0.0578164905882666)]], device=DEVICE)
model = NequIP(w_embed, w_lin1_a, w_rad1_a, w_rad2_a, w_lin2_s_a, w_lin2_v_a, w_lin1_s_b, w_lin1_v_b, w_rad1_b, w_rad2_b, w_lin2_b, w_sc_b, w_readout, shifts).to(DEVICE)
crystal_energies = model(crystal_positions, crystal_attrs, crystal_edges[:, int(2):int(5)], crystal_center_sel, crystal_neighbor_sel, crystal_pool)
crystal_energy = crystal_energies[int(0), int(0)]
crystal_forces = (-compute_grad(crystal_energy, crystal_positions))
print(print(crystal_energy))
print(print(reference_energy))
print(print(crystal_forces))
print(print(reference_forces))
mae_before_e = model.energy_mae(1000.0)
mae_before_f = model.force_mae(1000.0)
print(print(mae_before_e))
print(print(mae_before_f))
delta = model.fit_energy_offset()
print(print(delta))
print(print(model.energy_mae(1000.0)))
print(print(model.force_mae(1000.0)))
lr = 0.001
epochs = 1
final_loss = model.train(epochs, lr)
print(print(final_loss))
print(print(model.energy_mae(1000.0)))
print(print(model.force_mae(1000.0)))