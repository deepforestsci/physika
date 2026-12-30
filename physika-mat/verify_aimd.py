"""Gate for aimd.phyk: the Nose-Hoover chain NVT integrator against ASE, step for step.

The potential is a harmonic well per atom. That is a fixture, not physics: it is exactly
representable on both sides, so any disagreement is unambiguously the integrator rather than
a force-field mismatch. The real force field is MACE, and the gate checks separately that
forces taken as -grad(E, q) equal the analytic ones, which is the form MACE plugs into.

Physika computes in float32 and ASE in float64, so agreement is reported as a relative
deviation and expected at float32 noise, around 1e-6. A wrong integrator would be off by
orders of magnitude, not by rounding, and the trajectory test is run at several lengths so
that a drift that grows with step count would show.

    PYTHONPATH=/home/ary2260/Work/DeepChem-Materials \\
      ~/miniconda3/envs/pymol_env/bin/python verify_aimd.py
"""

import sys

import numpy as np
from ase import Atoms
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.nose_hoover_chain import NoseHooverChainNVT, NoseHooverChainThermostat

from verify_lattice import report, run_phyk

# The production settings from dcmat_aimd_utils.run_nhc_nvt_aimd.
TEMP_K = 300.0
TIMESTEP_FS = 0.5
TDAMP_FS = 50.0
TCHAIN = 3
TLOOP = 2

SYMBOLS = ["Si", "H", "Si", "H"]
MASSES = np.array([28.085, 1.008, 28.085, 1.008])
ANCHORS = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0],
                    [0.0, 2.2, 0.0], [1.4, 2.3, 0.3]])
KSPR = np.array([2.0, 3.0, 1.5, 4.0])
Q0 = ANCHORS + np.array([[0.10, -0.05, 0.02], [0.08, 0.03, -0.01],
                         [-0.06, 0.04, 0.05], [0.02, -0.07, 0.03]])
P0 = np.array([[0.30, -0.20, 0.10], [-0.05, 0.08, 0.02],
               [0.12, 0.06, -0.09], [0.03, -0.04, 0.07]])

NN = len(MASSES)
KT = units.kB * TEMP_K
DT = TIMESTEP_FS * units.fs
TDAMP = TDAMP_FS * units.fs
L = TLOOP * 3


def ase_divisor(tloop=TLOOP):
    """The divisor the installed ASE applies to each Suzuki-Yoshida sub-step.

    Older ASE divides by len(FOURTH_ORDER_COEFFS) = 3 whatever tloop is; newer ASE divides
    by tloop. The sub-steps sum to tloop/divisor times the length asked for, so record them.
    """
    thermostat = NoseHooverChainThermostat(NN, MASSES[:, None], TEMP_K, TDAMP, TCHAIN, tloop)
    deltas = []
    thermostat._integrate_nhc_loop = lambda p, delta: (deltas.append(delta), p)[1]
    thermostat.integrate_nhc(P0.copy(), 1.0)
    return float(round(tloop / sum(deltas)))


ASE_NDIV = ase_divisor()

IMPORTS = ("from aimd import hstep, eqi, mod3, sy_x, sy_deltas, Q_chain, S2_link, "
           "S2_down, S2_up, η_update, η_c, p_rescale, div_rows, kinetic, twoK, "
           "temperature, harmonic_forces, harmonic_forces_ad, harmonic_energy, "
           "nhc_energy, conserved_K, metric_factor\n\n")


class Harmonic(Calculator):
    """One independent harmonic well per atom: E = sum_i k_i |r_i - a_i|^2 / 2."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, anchors, kspr, **kw):
        super().__init__(**kw)
        self.anchors = np.asarray(anchors, float)
        self.kspr = np.asarray(kspr, float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.get_positions() - self.anchors
        e = 0.5 * float(np.sum(self.kspr[:, None] * d * d))
        self.results = {"energy": e, "free_energy": e,
                        "forces": -self.kspr[:, None] * d}


def lit1(v):
    return "[" + ", ".join(repr(float(x)) for x in v) + "]"


def lit2(M):
    return "[" + ", ".join(lit1(r) for r in M) + "]"


def decl(name, arr):
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        return f"{name}: ℝ[{arr.shape[0]}] = {lit1(arr)}\n"
    return f"{name}: ℝ[{arr.shape[0]},{arr.shape[1]}] = {lit2(arr)}\n"


def setup_block(tloop=TLOOP, ndiv=ASE_NDIV, springs=None):
    """The shared declarations every driver needs.

    ndiv defaults to the installed ASE's divisor; pass tloop for the Martyna-Tuckerman form.
    """
    nsub = tloop * 3
    return (
        f"nat: ℝ = {float(NN)}\n"
        f"Nf: ℝ = {float(3 * NN)}\n"
        f"M: ℝ = {float(TCHAIN)}\n"
        f"kT: ℝ = {KT!r}\n"
        f"dt: ℝ = {DT!r}\n"
        f"dt2: ℝ = {DT / 2!r}\n"
        f"τ: ℝ = {TDAMP!r}\n"
        + decl("m", MASSES)
        + decl("anc", ANCHORS)
        + decl("ks", KSPR if springs is None else springs)
        + decl("r0", Q0)
        + decl("p0", P0)
        + f"Q: ℝ[{TCHAIN}] = Q_chain(Nf, kT, τ, M)\n"
        + f"DSY: ℝ[{nsub}] = sy_deltas(dt2, {float(nsub)}, {float(nsub)}, {float(ndiv)})\n"
    )


def nhc_block(indent, tloop=TLOOP):
    """One call of the thermostat propagator, as the four single-output updates it factors into."""
    pad = " " * indent
    return (
        f"{pad}for c: ℕ({float(tloop * 3)}):\n"
        f"{pad}    dsy = DSY[c]\n"
        f"{pad}    pe = S2_down(pe, p, m, Q, kT, Nf, nat, M, dsy * 0.5, dsy * 0.25)\n"
        f"{pad}    eta = η_update(eta, pe, Q, dsy, M)\n"
        f"{pad}    p = p_rescale(p, pe, Q, dsy, nat)\n"
        f"{pad}    pe = S2_up(pe, p, m, Q, kT, Nf, nat, M, dsy * 0.5, dsy * 0.25)\n"
    )


def md_program(nsteps, forces_call="harmonic_forces(r, anc, ks, nat)", tail="",
               tloop=TLOOP, ndiv=ASE_NDIV, springs=None):
    """A full NHC-NVT run. The T-p-x-p-T factorisation, applied from right to left."""
    return (
        IMPORTS
        + setup_block(tloop, ndiv, springs)
        + f"r: ℝ[{NN},3] = r0 * 1.0\n"
        + f"p: ℝ[{NN},3] = p0 * 1.0\n"
        + f"pe: ℝ[{TCHAIN}] = zeros({TCHAIN})\n"
        + f"eta: ℝ[{TCHAIN}] = zeros({TCHAIN})\n"
        + f"for s: ℕ({float(nsteps)}):\n"
        + nhc_block(4, tloop)
        + f"    p = p + dt2 * {forces_call}\n"
        + "    r = r + dt * div_rows(p, m, nat)\n"
        + f"    p = p + dt2 * {forces_call}\n"
        + nhc_block(4, tloop)
        + tail
    )


def ase_run(nsteps):
    """The reference trajectory, with ASE's own internal state read back out."""
    atoms = Atoms(SYMBOLS, positions=Q0, masses=MASSES)
    atoms.calc = Harmonic(ANCHORS, KSPR)
    atoms.set_momenta(P0)
    md = NoseHooverChainNVT(atoms, timestep=DT, temperature_K=TEMP_K,
                            tdamp=TDAMP, tchain=TCHAIN, tloop=TLOOP)
    if nsteps:
        md.run(nsteps)
    return md


def reldev(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    scale = max(float(np.abs(want).max()), 1e-12)
    return float(np.abs(got - want).max() / scale)


# --------------------------------------------------------------------------- 5.1
def check_blocks():
    """Thermostat masses, Suzuki-Yoshida sub-steps, kinetic energy and temperature."""
    print("\n[5.1] building blocks")
    src = (IMPORTS + setup_block()
           + "Q\nDSY\n"
           + "kinetic(p0, m, nat)\n"
           + "temperature(p0, m, nat, Nf)\n")
    Q, DSY, ke, T = run_phyk(src, "aimd_blocks")

    wantQ = np.full(TCHAIN, KT * TDAMP**2)
    wantQ[0] *= 3 * NN
    w = 1 / (2 - 2 ** (1 / 3))
    wantDSY = np.array([w, -(2 ** (1 / 3)) * w, w] * TLOOP) * (DT / 2) / ASE_NDIV
    wantke = 0.5 * float(np.sum(P0**2 / MASSES[:, None]))
    wantT = 2 * wantke / (3 * NN * units.kB)

    ok = report("Q_chain (13a,13b): Q_1 = Nf kT tau^2, Q_j = kT tau^2",
                reldev(Q, wantQ) < 1e-6, f"reldev {reldev(Q, wantQ):.2e}")
    ok &= report(f"sy_deltas: {TLOOP} repeats of the 3 weights, ASE's divisor",
                 reldev(DSY, wantDSY) < 1e-6,
                 f"reldev {reldev(DSY, wantDSY):.2e}; sum is {np.sum(DSY)/(DT/2):.4f} x delta "
                 f"(this ASE divides by {ASE_NDIV:g}, tloop is {TLOOP} — see 5.6)")
    ok &= report("kinetic energy", reldev(ke, wantke) < 1e-6, f"{ke:.9f} vs {wantke:.9f}")
    ok &= report("temperature from 3N dof", reldev(T, wantT) < 1e-6, f"{T:.4f} K vs {wantT:.4f} K")
    return ok


# --------------------------------------------------------------------------- 5.2
def check_forces():
    """-grad(E, q) must equal the analytic forces: that is how MACE will supply them."""
    print("\n[5.2] forces from autograd vs analytic")
    src = (IMPORTS + setup_block()
           + f"r: ℝ[{NN},3] = r0 * 1.0\n"
           + "e: ℝ = harmonic_energy(r, anc, ks, nat)\n"
           + f"gr: ℝ[{NN},3] = grad(e, r)\n"
           + "harmonic_forces(r, anc, ks, nat)\n"
           + "harmonic_forces_ad(r, anc, ks, nat)\n")
    fa, fad = (np.asarray(v, float) for v in run_phyk(src, "aimd_forces"))
    want = -KSPR[:, None] * (Q0 - ANCHORS)
    ok = report("analytic forces match -k(q-a)", reldev(fa, want) < 1e-6,
                f"reldev {reldev(fa, want):.2e}")
    ok &= report("autograd forces match analytic", reldev(fad, fa) < 1e-6,
                 f"reldev {reldev(fad, fa):.2e}")
    return ok


# --------------------------------------------------------------------------- 5.3
def check_trajectory(step_list):
    """The whole integrator against ASE, at several trajectory lengths."""
    print("\n[5.3] trajectory against ase.md.nose_hoover_chain.NoseHooverChainNVT")
    ok = True
    for nsteps in step_list:
        src = md_program(nsteps) + "r\np\neta\npe\n"
        q, p, eta, pe = (np.asarray(v, float) for v in run_phyk(src, f"aimd_traj{nsteps}"))
        md = ase_run(nsteps)
        devs = {
            "q": reldev(q, md._q),
            "p": reldev(p, md._p),
            "eta": reldev(eta, md._thermostat._eta),
            "p_eta": reldev(pe, md._thermostat._p_eta),
        }
        worst = max(devs.values())
        ok &= report(
            f"{nsteps:>3} steps: positions, momenta and chain state",
            worst < 2e-5,
            "max reldev " + ", ".join(f"{k} {v:.1e}" for k, v in devs.items()),
        )
    return ok


# --------------------------------------------------------------------------- 5.4
def check_conserved(nsteps):
    """The Nose-Hoover chain conserves E_pot + E_kin + thermostat energy."""
    print(f"\n[5.4] conserved quantity over {nsteps} steps")
    tail = ("ep: ℝ = harmonic_energy(r, anc, ks, nat)\n"
            "ek: ℝ = kinetic(p, m, nat)\n"
            "et: ℝ = nhc_energy(eta, pe, Q, kT, Nf, M)\n"
            "ep + ek + et\n")
    src0 = md_program(0) + tail
    srcN = md_program(nsteps) + tail
    h0 = float(run_phyk(src0, "aimd_h0")[0])
    hN = float(run_phyk(srcN, "aimd_hN")[0])

    md = ase_run(nsteps)
    want = md.get_conserved_energy()

    ok = report("matches ASE's get_conserved_energy", reldev(hN, want) < 2e-5,
                f"{hN:.9f} vs {want:.9f}")
    drift = abs(hN - h0) / max(abs(h0), 1e-12)
    ok &= report(f"drift over {nsteps} steps is small", drift < 1e-3,
                 f"H0 = {h0:.9f}, HN = {hN:.9f}, relative drift {drift:.2e}")
    return ok


# --------------------------------------------------------------------------- 5.5
def check_bptt(nsteps):
    """Backpropagation through the whole trajectory, against central differences.

    This is the contrast with kmc.phyk. There the path was a sequence of categorical draws
    with exactly zero derivative, so a score-function estimator was unavoidable. The NHC
    integrator is built only from exp, * and +, so the trajectory is smooth in its inputs and
    the gradient is simply the derivative of the composed map.
    """
    print(f"\n[5.5] gradient through {nsteps} steps of MD")
    src = md_program(nsteps) + "obj: ℝ = sum(r)\nobj\ngrad(obj, r0)\n"
    obj, g = run_phyk(src, "aimd_bptt")
    g = np.asarray(g, float)

    def objective(q0):
        atoms = Atoms(SYMBOLS, positions=q0, masses=MASSES)
        atoms.calc = Harmonic(ANCHORS, KSPR)
        atoms.set_momenta(P0)
        md = NoseHooverChainNVT(atoms, timestep=DT, temperature_K=TEMP_K,
                                tdamp=TDAMP, tchain=TCHAIN, tloop=TLOOP)
        md.run(nsteps)
        return float(md._q.sum())

    h = 1e-4
    fd = np.zeros_like(Q0)
    for a in range(NN):
        for d in range(3):
            qp, qm = Q0.copy(), Q0.copy()
            qp[a, d] += h
            qm[a, d] -= h
            fd[a, d] = (objective(qp) - objective(qm)) / (2 * h)

    ok = report("objective matches ASE", reldev(obj, objective(Q0)) < 2e-5,
                f"{float(obj):.6f} vs {objective(Q0):.6f}")
    ok &= report("grad(sum(r_final), r0) matches central differences",
                 reldev(g, fd) < 1e-3,
                 f"max reldev {reldev(g, fd):.2e}, grad[0] = {np.round(g[0], 5).tolist()}")
    return ok


# --------------------------------------------------------------------------- 5.6
def check_tloop_invariance(nsteps):
    """tloop is documented as a number of sub-steps, so it must not change the physics.

    Older ASE scales each Suzuki-Yoshida sub-step by delta/len(FOURTH_ORDER_COEFFS), which is
    always delta/3, rather than by delta/tloop. Its thermostat therefore propagates for
    tloop*delta/3 and is correct only at tloop = 3. With the Martyna-Tuckerman divisor the
    trajectory stops depending on tloop, which is the whole point of the parameter.
    """
    print(f"\n[5.6] tloop must be a refinement, not a physical knob ({nsteps} steps)")
    tried = (1, 2, 3)

    def final_q(tloop, ndiv):
        src = md_program(nsteps, tloop=tloop, ndiv=ndiv) + "r\n"
        return np.asarray(run_phyk(src, f"aimd_tl{tloop}_{ndiv:g}")[0], float)

    ase_like = [final_q(t, 3.0) for t in tried]
    spread_ase = max(reldev(x, ase_like[-1]) for x in ase_like)
    fixed = [final_q(t, float(t)) for t in tried]
    spread_fixed = max(reldev(x, fixed[-1]) for x in fixed)

    ok = report(
        "with delta/tloop the trajectory is independent of tloop",
        spread_fixed < 1e-5,
        f"spread across tloop={tried} is {spread_fixed:.2e}",
    )
    ok &= report(
        "with older ASE's delta/3 it is not, confirming the defect",
        spread_ase > 100 * max(spread_fixed, 1e-9),
        f"spread {spread_ase:.2e} vs {spread_fixed:.2e} — "
        f"{spread_ase / max(spread_fixed, 1e-12):.0f}x larger",
    )
    ok &= report(
        "the delta/3 form at tloop=3 agrees with the corrected form, where the divisors coincide",
        reldev(ase_like[2], fixed[2]) < 1e-6,
        f"reldev {reldev(ase_like[2], fixed[2]):.2e}",
    )
    return ok


# --------------------------------------------------------------------------- 5.7
def check_conserved_K(nsteps):
    """Eq. (A4): K = P exp(eta_1) is conserved when there are no external forces.

    Setting every spring constant to zero makes sum_i F_i vanish, so the note's momentum-like
    invariant must hold exactly. It is an independent check on the thermostat alone: the
    momentum rescaling exp(-delta p_eta1/Q_1) has to be compensated precisely by exp(eta_1),
    and nothing about the force path enters.
    """
    print(f"\n[5.7] conserved momentum-like quantity K = P exp(eta_1), {nsteps} steps")
    zero = np.zeros(NN)
    tail = ("K: \u211d[3] = conserved_K(p, eta, nat)\nK\n"
            "metric_factor(eta, Nf, M)\n")
    K0, w0 = run_phyk(md_program(0, springs=zero) + tail, "aimd_K0")
    KN, wN = run_phyk(md_program(nsteps, springs=zero) + tail, "aimd_KN")
    K0, KN = np.asarray(K0, float), np.asarray(KN, float)

    wantK = P0.sum(0)
    ok = report("at t=0, K reduces to the total momentum (eta = 0)",
                reldev(K0, wantK) < 1e-6, f"{np.round(K0, 6).tolist()} vs {np.round(wantK, 6).tolist()}")
    ok &= report(f"K is conserved over {nsteps} free-particle steps",
                 reldev(KN, K0) < 1e-4, f"max reldev {reldev(KN, K0):.2e}")
    ok &= report("metric factor exp(Nf eta_1 + eta_c) is 1 at t=0",
                 abs(float(w0) - 1.0) < 1e-6, f"{float(w0):.9f}, and {float(wN):.6f} after {nsteps}")
    return ok


def main():
    quick = "--quick" in sys.argv
    steps = [1, 5] if quick else [1, 5, 20]
    print("Sub-goal 5 gate: Nose-Hoover chain NVT against ASE")
    print(f"{NN} atoms, {TEMP_K} K, {TIMESTEP_FS} fs, tchain={TCHAIN}, "
          f"tdamp={TDAMP_FS} fs, tloop={TLOOP}")

    ok = check_blocks()
    ok &= check_forces()
    ok &= check_trajectory(steps)
    ok &= check_conserved(steps[-1])
    ok &= check_bptt(3 if quick else 5)
    ok &= check_tloop_invariance(10 if quick else 40)
    ok &= check_conserved_K(10 if quick else 30)

    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
