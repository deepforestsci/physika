"""Offline exporter: the ML and RDKit side of the reference LKMC, reduced to literal tables.

Writes lkmc_tables.phyk, the only thing the Physika twin reads. The reference classifies a
site with SOAP -> scaler -> PCA -> nearest centroid. On this lattice SOAP is a sum over pairs
of atoms and the rest is linear, so each principal component is a sum over occupied slot pairs
of T[composition, class of the pair, species, species]. The exporter compares that form, with
the rounded numbers it writes, against the real classifier and refuses to write on a mismatch.

Usage:  PYTHONPATH=<DeepChem-Materials> python export_lkmc_tables.py
"""

import json
from pathlib import Path

import numpy as np
from ase import Atoms
from dscribe.descriptors import SOAP
from rdkit import Chem
from rdkit.Chem import Descriptors

from dcmat.core.data.ase_builder import get_ase_atoms_from_smiles
from dcmat.primitives.epitaxy_suite import lkmc_rate_models as RM
from dcmat.primitives.epitaxy_suite.epitaxy import EpitaxyWeights
from dcmat.primitives.epitaxy_suite.lkmc import System, get_si_100_lattice_3d

OUT = Path(__file__).resolve().parent / "lkmc_tables.phyk"
SPECIES = ("X", "Si", "Ge", "C", "H", "Cl")
SMILES = ("[SiH4]", "[GeH4]", "C[SiH3]")
NX, NS = 3, 9
PAD = 1e30  # score of a centroid that does not exist
FALLBACK = (5.0, 0.0, 0.0)
SOAP_ARGS = dict(periodic=True, r_cut=3.85, n_max=8, l_max=6, sigma=0.5)
IU = [(n, m) for n in range(8) for m in range(n, 8)]


def get_slots(at, system, sid):
    """The 16 neighbour ids and vectors of a site in canonical slot order."""
    ids = np.array(system[sid].neighbors)
    v = at.get_distances(sid, ids, mic=True, vector=True)
    near = set(system[sid].immediate_neighbors)
    o = sorted(range(len(ids)), key=lambda k: (ids[k] not in near, *(np.round(v[k][::-1], 3) + 0.0)))
    return ids[o], v[o]


def shell_offsets(at, system):
    out = np.zeros((4, 16, 3))
    for ph in range(4):
        sid = (ph + 4) * NS + 4  # ix = iy = 1, so no offset wraps
        ids, _ = get_slots(at, system, sid)
        out[ph] = np.c_[ids // NS - ph - 4, ids % 3 - 1, ids % NS // 3 - 1]
    return out


def molecules():
    sp, bd = -np.ones((3, 8)), -np.ones((3, 8, 4))
    xyz = np.zeros((3, 8, 3))
    mass, natoms = [], []
    for m, smi in enumerate(SMILES):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        mass.append(Descriptors.MolWt(mol))
        natoms.append(mol.GetNumAtoms())
        at = get_ase_atoms_from_smiles(smi)  # same atom order; turned at random on every call
        xyz[m, : len(at)] = at.positions - at.get_center_of_mass()
        for atom in mol.GetAtoms():
            sp[m, atom.GetIdx()] = SPECIES.index(atom.GetSymbol())
            for k, nbr in enumerate(atom.GetNeighbors()):
                bd[m, atom.GetIdx(), k] = nbr.GetIdx()
    return sp, bd, mass, natoms, xyz.round(5)


# ------------------------------------------------------------------- pairwise SOAP
def pair_soap(v):
    """G[i, j, n, m, l]: what atoms i and j (0 = centre) add to the SOAP of the centre."""
    labels = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl".split()  # one element per slot
    p = np.vstack([[0, 0, 0], v])
    soap = SOAP(species=labels, **SOAP_ARGS)
    d = np.ravel(soap.create(Atoms(labels, positions=p - p.min(0), cell=np.ptp(p, axis=0), pbc=(1, 1, 0)), centers=[0]))
    G = np.zeros((17, 17, 8, 8, 7))
    for a in range(17):
        for b in range(a, 17):
            block = d[soap.get_location((labels[a], labels[b]))]
            if a == b:
                for q, (n, m) in enumerate(IU):
                    G[a, a, n, m] = G[a, a, m, n] = block.reshape(7, 36)[:, q]
            else:
                G[a, b] = block.reshape(7, 8, 8).transpose(1, 2, 0)
                G[b, a] = G[a, b].transpose(1, 0, 2)
    return G


def pair_classes(Gs):
    """Class of every slot pair a <= b. Two pairs share a class when their G agree."""
    reps, cls = [], -np.ones((2, 16, 16))
    for ph, G in enumerate(Gs):
        for a in range(16):
            for b in range(a, 16):
                g = np.stack([G[a + 1, b + 1], G[b + 1, a + 1]])
                hit = [k for k, (r, diag) in enumerate(reps) if diag == (a == b) and np.abs(r - g).max() < 1e-6 * np.abs(r).max()]
                if not hit:
                    reps.append((g, a == b))
                cls[ph, a, b] = hit[0] if hit else len(reps) - 1
    return cls


def project(key, Gs, cls):
    """T[class, sa, sb, pc] and the constant part of the principal components."""
    scaler, pca, _ = RM.GLOBAL_ML_MODELS[key]
    codes = sorted(SPECIES.index(s) for s in key)
    zs = sorted(key, key=lambda s: 0 if s == "X" else Atoms(s).numbers[0])
    soap = SOAP(species=zs, **SOAP_ARGS)
    w = (pca.components_ / scaler.scale_).T
    base = -(w.T @ scaler.mean_) - pca.components_ @ pca.mean_

    def term(G, a, sa, b, sb):
        if zs.index(SPECIES[sa]) > zs.index(SPECIES[sb]):
            a, sa, b, sb = b, sb, a, sa
        block = w[soap.get_location((SPECIES[sa], SPECIES[sb]))]
        if sa != sb:
            return np.einsum("nml,lnmp->p", G[a, b], block.reshape(7, 8, 8, -1))
        g = G[a, b] if a == b else G[a, b] + G[b, a]
        return np.einsum("ql,lqp->p", np.array([g[n, m] for n, m in IU]), block.reshape(7, 36, -1))

    base = base + term(Gs[0], 0, 0, 0, 0)
    T = np.zeros((int(cls.max()) + 1, 4, 4, w.shape[1]))
    for c in range(len(T)):
        ph, a, b = np.argwhere(cls == c)[0]
        for sa in codes[1:]:
            for sb in codes[1:]:
                if a != b:
                    T[c, sa - 1, sb - 1] = term(Gs[ph], a + 1, sa, b + 1, sb)
            if a == b:  # one-body: the atom with itself and with the centre
                T[c, sa - 1, sa - 1] = term(Gs[ph], a + 1, sa, a + 1, sa) + term(Gs[ph], 0, 0, a + 1, sa)
    return T, base


# --------------------------------------------------------------------- energies
def energy(smi, key, cluster):
    d = RM.e_diffs_data.get(str((smi, key, cluster)))
    if d is None:
        return FALLBACK
    e = np.array(d["E_overall_apparent"])
    t = np.argmin(np.abs(e - np.median(e)))
    return d["E_intrinsic_forward"][t], d["E_desorption"][t], d["E_contact"][t]


def comp_key(bits):
    return tuple(sorted(("X",) + tuple(s for k, s in enumerate(SPECIES[1:5]) if bits >> k & 1)))


def classification(at, system):
    Gs = [pair_soap(get_slots(at, system, (4 + ph) * NS + 4)[1]) for ph in range(2)]
    cls = pair_classes(Gs)
    keys = [comp_key(b) for b in range(16)]
    modelled = [k for k in keys if k in RM.GLOBAL_ML_MODELS]
    # A listed composition without a model would be cluster 0 with real energies, not 5,0,0.
    assert not [k for k in keys if k in RM.surf_chem_results_paths and k not in modelled]
    comp = np.array([modelled.index(k) if k in modelled else len(modelled) for k in keys], float)
    kmax = max(len(RM.GLOBAL_ML_MODELS[k][2].cluster_centers_) for k in modelled)
    T, bases, C = [], [], np.tile((0.0, 0.0, PAD), (len(modelled), kmax, 1))
    E = np.tile(FALLBACK, (3, len(modelled) + 1, kmax, 1))
    for q, key in enumerate(modelled):
        t, base = project(key, Gs, cls)
        T.append(t.transpose(3, 0, 1, 2))
        bases.append(base)
        cen = RM.GLOBAL_ML_MODELS[key][2].cluster_centers_
        # |pc - c|^2 less |pc|^2, linear in the pair sum: safe for the Ge-H model, whose pc reach 1e16.
        C[q, :len(cen)] = np.c_[-2 * cen, (cen**2).sum(1) - 2 * cen @ base]
        if np.abs(t).max() > 1e9:
            # Fitted on 3 samples, all with a single H in the second shell. That case cancels to
            # rounding error; the reference always gives it cluster 0, so tilt the tie that way.
            C[q, 1:len(cen), 2] += 1e-5 * np.abs(C[q, :len(cen), 2]).max()
        for m, smi in enumerate(SMILES):
            E[m, q, :len(cen)] = [energy(smi, key, k) for k in range(len(cen))]
    sig = np.vectorize(lambda x: float(f"{x:.7g}"))
    return cls, comp, sig(np.array(T)), sig(C), sig(E), bases


def classify(codes, ph, cls, comp, T, C):
    """Python copy of surface_state, single precision included. codes: species in the 16 slots."""
    on = [a for a in range(16) if codes[a] > 0]
    q = int(comp[sum(1 << (s - 1) for s in {codes[a] for a in on})])
    if q == len(C):
        return q, 0, None
    pc = np.zeros(2, np.float32)
    for a in on:
        for b in on:
            if a <= b:
                pc += T[q, :, int(cls[ph % 2, a, b]), codes[a] - 1, codes[b] - 1].astype(np.float32)
    return q, int(np.argmin(C[q, :, :2].astype(np.float32) @ pc + C[q, :, 2].astype(np.float32))), pc


def check(at, system, tables, nz, n=400):
    """The rounded pairwise tables against the real get_surface + SOAP + model chain."""
    cls, comp, T, C, E, bases = tables
    slab = get_si_100_lattice_3d(NX, NX, (nz - 2.8) / 10, 3)
    assert len(slab) == nz * NS
    bare = System(slab, buried_empty_depth=None)
    rng, worst, seen, ties = np.random.default_rng(nz), 0.0, set(), 0
    for _ in range(n):
        sid = int(rng.integers(len(slab)))
        phase = (sid // NS - nz + 2) % 4  # diamond100 stacks from the top layer
        allowed = [s for s in range(1, 5) if rng.random() < 0.6] or [1]
        codes = rng.choice([0] + allowed, size=len(slab), p=rng.dirichlet([0.7] * (len(allowed) + 1)))
        codes[sid] = 0
        lattice = slab.copy()
        lattice.set_chemical_symbols([SPECIES[c] for c in codes])
        env = System(lattice, buried_empty_depth=None)  # sites only hold a weak reference to it
        surf = env[sid].get_surface()
        slot = np.zeros(16, int)
        full = get_slots(at, system, (4 + phase) * NS + 4)[1]
        for k, r in zip(*get_slots(slab, bare, sid)):
            d = np.abs(full - r).sum(1)
            assert d.min() < 1e-3
            slot[np.argmin(d)] = codes[k]
        q, k, pc = classify(slot, phase, cls, comp, T, C)
        key = tuple(sorted(set(surf.get_chemical_symbols())))
        seen.add(key)
        if pc is not None:
            scaler, pca, km = RM.GLOBAL_ML_MODELS[key]
            soap = RM.get_soap_descriptors(surf, centers=[surf.info["surface_site_id"]], r_cut=3.85)
            ref = pca.transform(scaler.transform(soap))[0]
            err = np.abs(pc + bases[q] - ref).max() / max(300.0, np.abs(T[q]).max())
            worst = max(worst, err)
            assert err < 1e-5, f"pairwise PCA off by {err} for {key}"
            d = np.sort(np.linalg.norm(km.cluster_centers_ - ref, axis=1))
            if d[1] - d[0] <= 2 * np.spacing(d[0]):
                ties += 1  # the reference itself is decided by rounding here
                continue
            assert k == RM.classify_point(ref, km)["cluster"], f"cluster mismatch for {key}"
        for m, smi in enumerate(SMILES):
            try:
                e = RM.predict_adsorption_ediff(surf, RM.e_diffs_data, RM.surf_chem_results_paths, smi, True)
            except Exception:  # what ClusterAdsorptionModel catches to fall back
                e = FALLBACK
            assert np.allclose(E[m, q, k], e, rtol=1e-6), f"energy mismatch for {smi} {key} {k}"
    print(f"nz={nz}: checked {n} environments, {len(seen)} compositions, worst relative PCA error {worst:.1e}, "
          f"{ties} skipped as rounding ties of the reference")


# ---------------------------------------------------------------------- writing
def literal(x, short):
    if np.ndim(x):
        return "[" + ", ".join(literal(y, short) for y in x) + "]"
    return f"{x:.0f}" if short and x == int(x) and abs(x) < 100 else repr(float(x))


def fn(name, x, note):
    x = np.asarray(x, float)
    short = bool((x != np.round(x)).any())  # an all-integer literal would become an integer tensor
    rows = (",\n            " if x.ndim > 1 else ", ").join(literal(r, short) for r in x)
    return f"# {note}\ndef {name}(): ℝ[{', '.join(map(str, x.shape))}]:\n    return [{rows}]\n"


def main():
    at = get_si_100_lattice_3d(NX, NX, 1.5, 3)  # 18 layers: shell_offsets is indexed by (L - nz + 2) mod 4
    system = System(at, buried_empty_depth=None)
    sp, bd, mass, natoms, xyz = molecules()
    names = EpitaxyWeights().weight_names
    bench = Path(RM.__file__).parent / "benchmarks"
    fit = {f: json.loads((bench / d / "best_weights/weights.json").read_text())
           for f, d in (("weights_vives", "Vives_et_al_2022"), ("weights_bozzo", "Bozzo_et_al_2000"))}
    tables = classification(at, system)
    for nz in (18, 17):
        check(at, system, tables, nz)
    cls, comp, T, C, E, _ = tables
    parts = [
        "# Generated by export_lkmc_tables.py. Do not edit.\n",
        fn("shell_offsets", shell_offsets(at, system), "(dL, dix, djy) of each neighbour slot, by layer phase (L - nz + 2) mod 4"),
        fn("mol_species", sp, "species code of each precursor atom: [SiH4], [GeH4], C[SiH3]"),
        fn("mol_bonds", bd, "bonded atoms of each precursor atom"),
        fn("mol_mass", mass, "molecular weight, g/mol"),
        fn("mol_natoms", natoms, "atoms per precursor"),
        fn("mol_positions", xyz, "atom positions about the centre of mass, Å, zero-padded"),
        "# weight index: " + ", ".join(f"{k} {n}" for k, n in enumerate(names)) + "\n",
        *(fn(f, [EpitaxyWeights(**w).to_dict()[n] for n in names], "fitted weights") for f, w in fit.items()),
        fn("comp_index", comp, "composition row by bitmask Si 1 + Ge 2 + C 4 + H 8; the last row is 'no model'"),
        fn("pair_class", cls, "class of slot pair a <= b, by parity of L - nz"),
        fn("pair_table", T, "[composition, principal component, pair class, species a, species b]"),
        fn("cluster_scores", C, "nearest centroid = lowest score s0 pc0 + s1 pc1 + s2; 1e30 pads"),
        fn("energies", E, "[precursor, composition, cluster]: chemisorption, desorption, contact, kcal/mol"),
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes; " + ", ".join(
        f"{n} {np.shape(x)}" for n, x in zip(("class", "comp", "T", "C", "E"), tables)))


if __name__ == "__main__":
    main()
