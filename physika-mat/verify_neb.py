"""Gate for neb.phyk: IDPP path, NEB forces and the FIRE relaxation against ASE, step for step.

A Lennard-Jones cluster in which one atom moves between two faces of a
tetrahedron. Both
NEB methods are checked: 'aseneb', the default of the ASE that dcmat pins, and
'improvedtangent', the default of newer ones.

    python verify_neb.py
"""

import sys
import warnings

import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.mep import NEB
from ase.mep.neb import idpp_interpolate
from ase.optimize.fire import FIRE
from ase.optimize.mdmin import MDMin

from verify_lattice import report, run_phyk

warnings.filterwarnings("ignore")

RUN = """from fire import fire_step, max_force
from neb import band_force, neb_forces, offsets, lengths, idpp_interpolate

def lj(x: ℝ[n, 3], F: ℝ[n, 3]): ℝ:
    e: ℝ = 0.0
    for p: ℕ(len(x)):
        F[p] = 0.0 * F[p]
        for q: ℕ(len(x)):
            if p != q:
                d = x[p] - x[q]
                s = 1.0 / sum(d * d)
                e = e + 2.0 * (s ** 6.0 - s ** 3.0)
                F[p] = F[p] + 24.0 * s * (2.0 * s ** 6.0 - s ** 3.0) * d
    return e

def path(r: ℝ[m, n, 3], old: ℝ): ℝ:
    free: ℝ[n] = zeros(len(r[0]))
    for p: ℕ(len(free)):
        free[p] = 1.0
    return idpp_interpolate(r, free, old)

def relax(r: ℝ[m, n, 3], old: ℝ, fmax: ℝ, steps: ℝ): ℝ[w]:
    m: ℝ = len(r)
    st: ℝ[3] = [0.1, 0.1, 0.0 - 1.0]
    v: ℝ[m, n, 3] = 0.0 * r
    F: ℝ[m, n, 3] = 0.0 * r
    E: ℝ[w] = zeros(m + 1)
    k: ℝ = 0.0
    for s: ℕ(steps):
        for b: ℕ(m):
            E[b] = lj(r[b], F[b])
        neb_forces(r, F, E[0:m], old)
        if band_force(F) >= fmax:
            fire_step(r, v, F, st)
            k = k + 1.0
    for b: ℕ(m):
        E[b] = lj(r[b], F[b])
    E[m] = k
    return E

"""
TETRA = 1.12 * np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.866, 0], [0.5, 0.289, 0.816]])


def capped(k):
    """The tetrahedron with a fifth atom on the face opposite atom k, relaxed."""
    at = Atoms("Ar5", positions=np.vstack([TETRA, 2 * np.delete(TETRA, k, 0).mean(0) - TETRA[k]]))
    at.calc = LennardJones(rc=100.0)
    FIRE(at, logfile=None).run(fmax=0.001, steps=1000)
    return at.positions


START, END = capped(3), capped(2)
M = 7


def band(method):
    imgs = [Atoms("Ar5", positions=START) for _ in range(M - 1)] + [Atoms("Ar5", positions=END)]
    for im in imgs:
        im.calc = LennardJones(rc=100.0)
    return imgs, NEB(imgs, method=method)


def lit(x):
    return "[" + ", ".join(lit(y) for y in x) + "]" if np.ndim(x) else repr(float(x))


def main():
    ok = True
    for old, method in ((1, "aseneb"), (0, "improvedtangent")):
        print(f"\n{method}")
        r0 = np.array([START] * (M - 1) + [END])
        src, budgets = RUN, (1, 10, 50, 300)
        for b in budgets:
            src += (f"r{b}: ℝ[{M}, 5, 3] = {lit(r0)}\npath(r{b}, {old}.0)\nr{b}\n"
                    f"relax(r{b}, {old}.0, 0.1, {b}.0)\nr{b}\n")
        vals = run_phyk(src, "neb")
        for j, b in enumerate(budgets):
            k, idpp, e, r = (np.array(v) for v in vals[4 * j : 4 * j + 4])
            imgs, neb = band(method)
            neb.interpolate()
            steps = []
            idpp_interpolate(neb, traj=None, log=None, steps=100,
                             optimizer=lambda *a, **kw: steps.append(MDMin(*a, **kw)) or steps[0])
            want = np.array([im.positions for im in imgs])
            if j == 0:
                ok &= report("IDPP path", np.abs(idpp - want).max() < 1e-4 and k == steps[0].nsteps,
                             f"steps {k:.0f}/{steps[0].nsteps}, max |dr| {np.abs(idpp - want).max():.1e} Å")
            opt = FIRE(neb, logfile=None)
            opt.run(fmax=0.1, steps=b)
            want, we = np.array([im.positions for im in imgs]), np.array([im.get_potential_energy() for im in imgs])
            err = np.abs(r - want).max()
            ok &= report(f"budget {b}", err < 1e-3 and e[-1] == opt.nsteps and np.allclose(e[:-1], we, atol=1e-3),
                         f"steps {e[-1]:.0f}/{opt.nsteps}, max |dr| {err:.1e} Å, barrier {e[:-1].max() - e[0]:.4f}/{we.max() - we[0]:.4f} eV "
                         f"at image {e[:-1].argmax()}")
    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
