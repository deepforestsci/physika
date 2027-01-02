"""Gate for mace.phyk: energies and forces against the official mace package (0.3.17, float64),
then ten FIRE steps, a short NEB and 20 fs of MD at 2473 K against ASE driven by that package,
and neb_mace.phyk against the unmodified run_neb of dcmat. The reference values
are stored in mace_reference.json, so mace itself is not needed;
run export_mace_weights.py first.

    python verify_mace.py
"""

import ast
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ase.io import read

from verify_lattice import PHYSIKA, report

HERE = Path(__file__).parent
REF = json.loads((HERE / "mace_reference.json").read_text())
HEAD = "from mace import mace_energy, mace_forces\n"
RELAX = HEAD + """from fire import fire_step, max_force
from neb import band_force, neb_forces, idpp_interpolate

def relax(r: ℝ[n, 3], z: ℝ[n], cell: ℝ[3, 3], pbc: ℝ[3], steps: ℝ): ℝ[n, 3]:
    st: ℝ[3] = [0.1, 0.1, 0.0 - 1.0]
    v: ℝ[n, 3] = 0.0 * r
    for s: ℕ(steps):
        F = mace_forces(r, z, cell, pbc)
        fire_step(r, v, F, st)
    return r

def neb(r: ℝ[m, n, 3], z: ℝ[n], cell: ℝ[3, 3], pbc: ℝ[3], steps: ℝ): ℝ[m, n, 3]:
    st: ℝ[3] = [0.1, 0.1, 0.0 - 1.0]
    v: ℝ[m, n, 3] = 0.0 * r
    F: ℝ[m, n, 3] = 0.0 * r
    E: ℝ[m] = zeros(len(r))
    free: ℝ[n] = zeros(len(z))
    for p: ℕ(len(z)):
        free[p] = 1.0
    idpp_interpolate(r, free, 0.0)
    for s: ℕ(steps):
        for b: ℕ(len(r)):
            E[b] = mace_energy(r[b], z, cell, pbc)
            F[b] = mace_forces(r[b], z, cell, pbc)
        neb_forces(r, F, E, 0.0)
        fire_step(r, v, F, st)
    return r

"""


def run(name, source):
    path = HERE / f"_verify_mace_{name}.phyk"
    path.write_text(source, encoding="utf-8")
    try:
        p = subprocess.run([PHYSIKA, path],
                           capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""})
    finally:
        path.unlink()
    if p.returncode:
        raise RuntimeError(f"{name}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return [np.array(ast.literal_eval(line.rsplit(" ∈ ", 1)[0]))
            for line in p.stdout.splitlines() if " ∈ " in line and line[0] in "[-0123456789"]


def inputs(c):
    n = len(c["z"])
    return (f"r: ℝ[{n}, 3] = {c['r']}\nz: ℝ[{n}] = {c['z']}\n"
            f"cell: ℝ[3, 3] = {c['cell']}\npbc: ℝ[3] = {c['pbc']}\n")


def single_point(name):
    c = REF[name]
    e, f = run(name, HEAD + inputs(c) + "mace_energy(r, z, cell, pbc)\nmace_forces(r, z, cell, pbc)\n")
    de, df = abs(e - c["E"]) / len(c["z"]), np.abs(f - c["F"]).max()
    return name, de < 1e-5 and df < 1e-4, f"|dE| {de:.1e} eV/atom, max |dF| {df:.1e} eV/Å"


def fire(_):
    ref = REF["fire"]
    r = run("fire", RELAX + inputs(REF["SiGeC_unwrapped"]) + f"relax(r, z, cell, pbc, {ref['steps']}.0)\n")[0]
    err = np.abs(r - ref["r"]).max()
    return f"FIRE, {ref['steps']} steps", err < 1e-4, f"max |dr| {err:.1e} Å"


def neb(_):
    ref = REF["neb"]
    band = [ref["start"]] * 4 + [ref["end"]]
    box = {"r": ref["start"], "z": ref["z"], "cell": np.eye(3).tolist(), "pbc": [0.0] * 3}
    r = run("neb", RELAX + inputs(box) + f"band: ℝ[5, 4, 3] = {band}\nneb(band, z, cell, pbc, {ref['steps']}.0)\n")[0]
    err = np.abs(r - ref["r"]).max()
    return f"NEB, {ref['steps']} steps", err < 1e-4, f"max |dr| {err:.1e} Å"


def md(name):
    ref = REF[name]
    decl = "".join(f"{k}: ℝ[8] = {ref[v]}\n" for k, v in (("m", "m"), ("free", "free")))
    p0, log, r, p = run(name, "from aimd_mace import maxwell_boltzmann, integrate_nhc, run_nhc_nvt_aimd\n"
                        "from aimd import S2_down, S2_up, Q_chain, sy_deltas, kinetic, nhc_energy\n"
                        + HEAD + inputs(REF["SiGeC_unwrapped"]) + decl + f"ξ: ℝ[8, 3] = {ref['xi']}\n"
                        "p: ℝ[8, 3] = maxwell_boltzmann(ξ, m, free, 2473.0)\np\n"
                        f"run_nhc_nvt_aimd(\"_verify_mace_{name}\", r, p, m, z, cell, pbc, free, 2473.0, 1.0, 20.0, {name[2:]}.0)\nr\np\n")
    path = Path(f"_verify_mace_{name}.traj")
    frames = read(path, index=":")
    path.unlink()
    saved = len(frames) == len(ref["traj"])
    if saved:
        # Everything a frame holds must agree with ASE.
        saved = all(np.abs(f.positions - q).max() < 1e-4 and abs(f.get_potential_energy() - row[0]) < 1e-3
                    and abs(f.get_kinetic_energy() - row[1]) < 1e-3
                    and np.allclose(f.get_masses(), ref["m"]) and f.pbc.all()
                    and np.allclose(f.cell, REF["SiGeC_unwrapped"]["cell"])
                    and list(f.constraints[0].index) == [0, 1, 2]
                    for f, q, row in zip(frames, ref["traj"], ref["log"]))
        saved &= np.abs(frames[0].get_forces(apply_constraint=False) - REF["SiGeC_unwrapped"]["F"]).max() < 1e-4
    err = [np.abs(a - b).max() for a, b in ((p0, ref["p0"]), (r, ref["r"]), (p, ref["p"]), (log, ref["log"]))]
    return (f"MD, 20 steps, ndiv {name[2:]}", max(err) < 1e-3 and saved,
            f"{len(frames)} frames saved, max error:"
            " start momenta {:.1e}, positions {:.1e} Å, momenta {:.1e}, energies {:.1e} eV".format(*err))


def path(name):
    ref, c = REF[name], REF["slab_H"]
    out = run(name, "from fire import fire_step, max_force\nfrom mace import mace_energy\n"
                    "from neb import band_force, neb_forces, offsets, lengths, idpp_interpolate\n"
                    "from neb_mace import band_energies, relax, run_leg, run_neb\n" + inputs(c)
              + "".join(f"{k}: ℝ[17, 3] = {x}\n" for k, x in zip(("start", "mid", "end"), ref["states"]))
              + f"free: ℝ[17] = {[0.0] * 16 + [1.0]}\n"
              f'run_neb("_verify_mace_{name}", start, mid, end, z, cell, pbc, free, 4.0, 6.0, 0.1, {name[4:]}.0)\n')
    file = Path(f"_verify_mace_{name}.traj")
    frames = read(file, index=":")
    file.unlink()
    slab = np.array(c["r"])[:16]
    dr = max(max(np.abs(f.positions[16] - h).max(), np.abs(f.positions[:16] - slab).max())
             for f, h in zip(frames, ref["h"]))
    de = np.abs(out[0].T - ref["E"]).max()
    return (f"run_neb of dcmat, two legs, old = {name[4:]}", dr < 1e-4 and de < 0.02 and len(frames) == len(ref["h"]),
            f"{len(frames)} images, max |dr| {dr:.1e} Å, |dE| {de:.1e} kcal/mol")


def barriers(name):
    c = REF[name]
    n, k = len(c["z"]), c["fixed"]
    src = ("from fire import fire_step, max_force\nfrom mace import mace_energy\n"
           "from neb import band_force, neb_forces, offsets, lengths, idpp_interpolate\n"
           "from neb_mace import band_energies, relax, run_leg, run_neb\n"
           "from neb_lkmc import calculate_lkmc_barriers\n"
           f"z: ℝ[{n}] = {[float(q) for q in c['z']]}\ncell: ℝ[3, 3] = {c['cell']}\npbc: ℝ[3] = {c['pbc']}\n"
           f"free: ℝ[{n}] = {[0.0] * k + [1.0] * (n - k)}\n")
    for t, states in enumerate(c["states"]):
        src += "".join(f"{q}{t}: ℝ[{n}, 3] = {x}\n" for q, x in zip("abc", states))
        src += (f'E{t} = run_neb("_verify_mace_{name}", a{t}, b{t}, c{t}, z, cell, pbc, free, 4.0, 10.0, 0.1, 1.0)\n'
                f"calculate_lkmc_barriers(E{t})\n")
    out = run(name, src)
    Path(f"_verify_mace_{name}.traj").unlink()
    keys = ("E_intrinsic_forward", "E_desorption", "E_contact", "E_overall_apparent")
    de = [np.abs(o - [e[q] for q in keys]).max() for o, e in zip(out, c["e"])]
    return ("barriers of estimated_adsorption_ebarr, SiH4 on Si(100)", len(out) == 3 and max(de) < 0.05,
            f"3 trials, |dE| {', '.join(f'{x:.1e}' for x in de)} kcal/mol")


def main():
    jobs = [(single_point, n) for n in REF if "E" in REF[n] and "F" in REF[n]]
    jobs += [(fire, None), (neb, None), (md, "md2"), (md, "md3"), (path, "path0"), (path, "path1"), (barriers, "barriers")]
    with ThreadPoolExecutor(4) as pool:
        ok = [report(*x) for x in pool.map(lambda j: j[0](j[1]), jobs)]
    print("\nALL PASS" if all(ok) else "\nFAILURES ABOVE")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
