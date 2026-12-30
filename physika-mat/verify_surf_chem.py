"""Gate for surf_chem.phyk against dcmat.

[1] every setup step on random surfaces, against the functions of dcmat_surface_utils.py
[2] the whole of estimated_adsorption_ebarr (SiH4 on bare Si(100), 60 MD steps, first run without
    dissociation) on the random numbers the unmodified reference drew; stored in
    mace_reference.json, so mace is not needed, but run export_mace_weights.py first

    PYTHONPATH=<DeepChem-Materials> python verify_surf_chem.py
"""

import ast
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

warnings.filterwarnings("ignore")
from dcmat.primitives import surface_chemistry_suite
from dcmat.primitives.epitaxy_suite import lkmc

sys.path.append(str(Path(list(surface_chemistry_suite.__path__)[0]) / "ray_pipeline/ray_code"))
import dcmat_surface_utils as ref

from verify_kmc import decl
from verify_lattice import report, run_phyk

HERE = Path(__file__).parent
SPECIES = ["X", "Si", "Ge", "C", "H", "Cl"]
MODULES = ("aimd", "fire", "neb", "mace", "aimd_mace", "neb_mace", "neb_lkmc", "lkmc_tables", "surf_chem")
IMPORTS = "from lkmc_adsorb import get_sites\nfrom lkmc import get_si_100_lattice_3d\n" + "".join(
    f"from {m} import {', '.join(re.findall(r'^def (\w+)', (HERE / f'{m}.phyk').read_text(), re.M))}\n" for m in MODULES)
MOLECULES = np.array(ast.literal_eval(re.search(r"def mol_positions.*?return (.*?\]\]\])\n",
                                                (HERE / "lkmc_tables.phyk").read_text(), re.S).group(1)))
CODES = ("SiH4", "GeH4", "CSiH6")


def rows(atoms):
    """x, y, z, species; surface atoms (all but the molecule) sorted, as their order is arbitrary."""
    return np.c_[atoms.positions, [SPECIES.index(s) for s in atoms.symbols]]


def ordered(A, a):
    A = np.array(A)
    return np.r_[A[:a][np.lexsort(A[:a, :3].round(2).T)], A[a:]]


def steps(n=24):
    rng, src, want = np.random.default_rng(1), IMPORTS, []
    for t in range(n):
        layers, m = 10 + t % 4, t % 3
        occ = np.zeros(layers * 9)
        occ[:27] = 1
        if t > 2:  # the first cases are the bare slab
            occ[18:54] = rng.choice(6, size=36, p=[0.4, 0.25, 0.1, 0.1, 0.1, 0.05])
        p = 27 if t < 3 else int(rng.integers(18, 54))
        occ[p] = 0
        u = rng.random(4)
        slab = lkmc.get_si_100_lattice_3d(3, 3, (layers - 2.9) / 10, 3)
        assert len(slab) == len(occ)
        slab.set_chemical_symbols([SPECIES[int(o)] for o in occ])
        system = lkmc.System(slab, buried_empty_depth=None)
        surf = system[p].get_surface()
        mol = Atoms(CODES[m], positions=MOLECULES[m][: 5 if m < 2 else 8])
        start = ref.get_system(surf, 7, mol, rotation_config=dict(angle=180 * u[3], axis=u[:3].copy()))
        contact = ref.generate_contact_state(start, vdw_buffer=-1.5, step_size=0.1, initial_offset=7)
        final = contact.copy()
        final.positions += rng.normal(size=(len(final), 3)) * (0.2 + t % 2)
        want.append((len(surf) - 1, rows(start), rows(contact), np.diag(start.cell), len(surf),
                     ref.check_if_dissociated_by_distance(contact, final, stretch_tolerance=1),
                     np.hypot(*(start.info["target_site_pos"] - centred(start, surf))[:2])))
        src += (decl(f"occ{t}", occ) + decl(f"u{t}", u) + decl(f"F{t}", rows(final))
                + f"A{t} = get_surface(occ{t}, get_sites(3.0, 3.0, {layers}.0, shell_offsets()), {p}.0, 3.0, 3.0, {layers}.0)\n"
                f"S{t} = get_system(A{t}, {m}.0, u{t})\nS{t}\nC{t} = generate_contact_state(S{t}, len(A{t}))\nC{t}\n"
                f"check_if_dissociated_by_distance(C{t}, F{t}, len(A{t}))\n")
    out = run_phyk(src, "surf_steps")
    err, cells, broken, off = [], True, [], []
    for t, (a, start, contact, cell, _, diss, stale) in enumerate(want):
        S, C, grown = out[3 * t : 3 * t + 3]
        same = np.shape(S) == start.shape
        err.append([np.abs(ordered(x, a) - ordered(y, a)).max() if same else np.inf for x, y in ((S, start), (C, contact))])
        cells &= np.allclose(cell, [11, 11, 15])
        broken.append((float(np.ravel(grown)[0]) > 1) == diss)
        off.append(stale)
    err, yes = np.array(err), sum(w[5] for w in want)
    return [("cell is 11 x 11 x 15 Å", cells, f"{n} surfaces"),
            ("get_surface and get_system", err[:, 0].max() < 1e-4, f"max |dr| {err[:, 0].max():.1e} Å"),
            ("generate_contact_state", err[:, 1].max() < 1e-4,
             f"max |dr| {err[:, 1].max():.1e} Å; the reference misplaces the site by {min(off):.1f} to {max(off):.1f} Å"),
            ("check_if_dissociated_by_distance", all(broken), f"{yes} of {n} dissociated")]


def centred(system, surf):
    """Where the site is after get_system has centred the atoms."""
    k = surf.info["surface_site_id"]
    first = 0 if k else 1
    return surf[k].position + system.positions[0] - surf.positions[first]


def pipeline():
    c = json.loads((HERE / "mace_reference.json").read_text())["ebarr"]
    n = len(c["states"][0])
    xi = np.zeros((len(c["xi"]), 24, 3))
    xi[:, :n] = c["xi"]
    src = (IMPORTS + decl("U", c["U"]) + f"ξ: ℝ[{len(xi)}, 24, 3] = {xi.tolist()}\n" + "occ: ℝ[90] = get_si_100_lattice_3d(3.0, 3.0, 10.0, 3.0)\n"
           "nb = get_sites(3.0, 3.0, 10.0, shell_offsets())\n"
           f'estimated_adsorption_ebarr("_verify_surf", occ, nb, 27.0, 3.0, 3.0, 10.0, 0.0, U, ξ, {c["steps"]}.0, 4.0, 10.0, 1.0)\n')
    try:
        got = run_phyk(src, "surf_ebarr")[-1]
        final = read("_verify_surf_md.traj", index=-1).positions
    finally:
        for f in ("_verify_surf_md.traj", "_verify_surf.traj"):
            Path(f).unlink(missing_ok=True)
    want = [c["e"][k] for k in ("E_intrinsic_forward", "E_desorption", "E_contact", "E_overall_apparent")]
    dr = np.abs(final[-5:] - np.array(c["states"][2])[-5:]).max()
    return [("estimated_adsorption_ebarr", dr < 0.01 and np.allclose(got, want, atol=0.05),
             f"{c['trials']} MD runs; end state {dr:.1e} Å off; energies {np.round(got, 3).tolist()} want {np.round(want, 3).tolist()}")]


def main():
    with ThreadPoolExecutor() as pool:
        jobs = [pool.submit(f) for f in (steps, pipeline)]
        ok = all([report(*r) for j in jobs for r in j.result()])
    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
