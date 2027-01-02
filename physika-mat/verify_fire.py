"""Gate for fire.phyk: the FIRE optimiser against ASE, step for step, on three potentials.

Harmonic wells of unequal stiffness, the same wells 100 times softer so that the time step
reaches its cap, and a Lennard-Jones cluster. Checked after several step
budgets: positions, time step, and the number of steps taken before max force < fmax.

    python verify_fire.py
"""

import sys

import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.optimize.fire import FIRE

from verify_aimd import ANCHORS, KSPR, Harmonic
from verify_kmc import decl
from verify_lattice import report, run_phyk

LJ = """
def lj_forces(r: ℝ[n, 3]): ℝ[n, 3]:
    F: ℝ[n, 3] = zeros(len(r), 3)
    for p: ℕ(len(r)):
        for q: ℕ(len(r)):
            if p != q:
                d = r[p] - r[q]
                s = 1.0 / sum(d * d)
                F[p] = F[p] + 24.0 * s * (2.0 * s ** 6.0 - s ** 3.0) * d
    return F
"""
RUN = """
def relax(r: ℝ[n, 3], anc: ℝ[n, 3], ks: ℝ[n], fmax: ℝ, steps: ℝ): ℝ[4]:
    st: ℝ[3] = [0.1, 0.1, 0.0 - 1.0]
    v: ℝ[n, 3] = zeros(len(r), 3)
    out: ℝ[4] = zeros(4)
    for s: ℕ(steps):
        F = FORCES
        if max_force(F) >= fmax:
            fire_step(r, v, F, st)
            out[0] = out[0] + 1.0
    out[1] = st[0]
    out[2] = max_force(FORCES)
    return out
"""
TETRA = 1.3 * np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.87, 0], [0.5, 0.3, 0.8]])
BUDGETS = (1, 2, 10, 40, 400)


def ase_run(r0, calc, fmax, steps):
    at = Atoms("Si" * len(r0), positions=r0, calculator=calc)
    opt = FIRE(at, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return at.positions, opt.nsteps, opt.dt, np.linalg.norm(at.get_forces(), axis=1).max()


def check(name, r0, calc, forces, fmax, ks=KSPR):
    print(f"\n{name}, fmax {fmax}")
    src = ("from fire import fire_step, max_force\nfrom aimd import harmonic_forces\n" + LJ
           + RUN.replace("FORCES", forces) + decl("anc", ANCHORS) + decl("ks", ks))
    for b in BUDGETS:
        src += decl(f"r{b}", r0) + f"relax(r{b}, anc, ks, {fmax}, {b}.0)\nr{b}\n"
    vals, ok = run_phyk(src, "fire"), True
    for j, b in enumerate(BUDGETS):
        (n, dt, f, _), r = vals[2 * j], np.array(vals[2 * j + 1])
        want_r, want_n, want_dt, want_f = ase_run(r0, calc(), fmax, b)
        err = np.abs(r - want_r).max()
        ok &= report(f"budget {b}", err < 1e-4 and n == want_n and np.isclose(dt, want_dt, rtol=1e-5),
                     f"steps {n:.0f}/{want_n}, dt {dt:.4f}/{want_dt:.4f}, max |dr| {err:.1e} Å, "
                     f"max force {f:.4f}/{want_f:.4f}")
    return ok


def main():
    far = ANCHORS + np.array([[1.0, -0.5, 0.2], [0.8, 0.3, -0.1], [-0.6, 0.4, 0.5], [0.2, -0.7, 0.3]])
    ok = check("harmonic wells", far, lambda: Harmonic(ANCHORS, KSPR), "harmonic_forces(r, anc, ks, 4)", 0.05)
    ok &= check("soft wells", far, lambda: Harmonic(ANCHORS, KSPR / 100), "harmonic_forces(r, anc, ks, 4)", 0.0005,
                KSPR / 100)
    ok &= check("Lennard-Jones cluster", TETRA, lambda: LennardJones(rc=100.0), "lj_forces(r)", 0.05)
    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
