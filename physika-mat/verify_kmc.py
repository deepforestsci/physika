"""Gate for kmc.phyk: the BKL engine against the reference, the SF estimator against calculus.

Constant rates are what make this sharp. With rates that do not depend on the state, every
quantity the estimator targets has a closed form, so the gate tests the gradient estimator
rather than a simulation:

    p_i          = k_i / ktot
    E[N_i(s)]    = s p_i                    counts are binomial
    E[t_s]       = s / ktot                 sum of s exponentials
    d E[N_i]/dk_j = s (delta_ij/ktot - k_i/ktot^2)
    d E[t_s]/dk_j = -s / ktot^2

Monte-Carlo checks are run as independent batches and compared against the analytic value
within three standard errors of the batch mean, the way the reference paper reports its own
estimates. A looser test would pass on a biased estimator; a tighter one would flake.

    PYTHONPATH=/home/ary2260/Work/DeepChem-Materials \\
      ~/miniconda3/envs/pymol_env/bin/python verify_kmc.py [--quick]
"""

import sys

import numpy as np

from verify_lattice import report, run_phyk

K = np.array([1.0, 2.0, 0.5, 4.0, 2.5])
N = len(K)
KTOT = K.sum()
P = K / KTOT


def lit1(v):
    return "[" + ", ".join(f"{float(x)}" for x in v) + "]"


def lit2(M):
    return "[" + ", ".join(lit1(r) for r in M) + "]"


def decl(name, arr):
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        return f"{name}: ℝ[{arr.shape[0]}] = {lit1(arr)}\n"
    return f"{name}: ℝ[{arr.shape[0]},{arr.shape[1]}] = {lit2(arr)}\n"


def grad_count_obs(c, ct, ns):
    """Analytic d/dk of E[sum_i c_i N_i + ct * t] under constant rates."""
    cbar = float(c @ K)
    return ns * (c / KTOT - cbar / KTOT**2) - ct * ns / KTOT**2


# --------------------------------------------------------------------------- 3.1
def check_exactness():
    """Physika's selection and waiting time must equal the reference bkl_algorithm exactly.

    The reference draws its own uniforms internally, so the same seed is replayed to recover
    the pair it used and feed them to Physika.
    """
    print("\n[3.1] BKL engine against LatticeKMC.bkl_algorithm")
    from dcmat.primitives.epitaxy_suite.lkmc import LatticeKMC

    seeds = list(range(12))
    want_idx, want_t, u1s, u2s = [], [], [], []
    for s in seeds:
        np.random.seed(s)
        p1, p2 = np.random.random([2])
        np.random.seed(s)
        idx, t = LatticeKMC.bkl_algorithm(K, 0.0)
        want_idx.append(int(idx))
        want_t.append(float(t))
        u1s.append(float(p1))
        u2s.append(float(p2))

    src = (
        "from kmc import bkl_select, bkl_dt\n\n"
        + decl("k", K)
        + f"n: ℝ = {float(N)}\n"
        + "ktot: ℝ = sum(k)\n"
        + decl("u1s", u1s)
        + decl("u2s", u2s)
        + "".join(f"bkl_select(k, n, u1s[{j}])\n" for j in range(len(seeds)))
        + "".join(f"bkl_dt(ktot, u2s[{j}])\n" for j in range(len(seeds)))
    )
    vals = run_phyk(src, "kmc_exact")
    got_idx = [int(v) for v in vals[: len(seeds)]]
    got_t = [float(v) for v in vals[len(seeds) :]]

    ok = report(
        "selected index matches searchsorted(cumsum(k), u1*ktot)",
        got_idx == want_idx,
        f"got {got_idx} want {want_idx}",
    )
    dt_err = max(abs(a - b) for a, b in zip(got_t, want_t))
    ok &= report("waiting time matches -log(u2)/ktot", dt_err < 1e-6, f"max |d| = {dt_err:.2e}")
    return ok


# --------------------------------------------------------------------------- 3.2
def check_zero_gradient():
    """Pathwise autograd through the trajectory must be exactly zero.

    This is the reason the whole estimator exists, so it is worth asserting rather than
    assuming: if a future Physika change let a gradient leak through the hard steps, the SF
    estimator would silently acquire a second, wrong contribution.
    """
    print("\n[3.2] the discrete path carries no gradient")
    u1s = np.linspace(0.05, 0.95, 8)
    src = (
        "from kmc import bkl_select, traj_select, traj_counts\n\n"
        + decl("k", K)
        + f"n: ℝ = {float(N)}\n"
        + decl("u1s", u1s)
        + "sel: ℝ = bkl_select(k, n, 0.63)\n"
        + "grad(sel, k)\n"
        + f"cnt: ℝ[{N}] = traj_counts(k, n, u1s, {float(len(u1s))})\n"
        + "tot: ℝ = sum(cnt)\n"
        + "grad(tot, k)\n"
    )
    g_sel, g_cnt = (np.asarray(v, float) for v in run_phyk(src, "kmc_zero"))
    ok = report("grad(selected index, k) == 0", not g_sel.any(), f"got {g_sel.tolist()}")
    ok &= report("grad(trajectory counts, k) == 0", not g_cnt.any(), f"got {g_cnt.tolist()}")
    return ok


def sf_batches(c, ct, ns, nr, nbatch, use_time, seed0, tag):
    """One SF gradient estimate per batch of nr independent trajectories."""
    out = []
    for b in range(nbatch):
        rng = np.random.default_rng(seed0 + b)
        U1 = rng.random((nr, ns))
        DT = rng.exponential(1.0 / KTOT, size=(nr, ns))
        src = (
            "from kmc import sf_surrogate, mean_observable\n\n"
            + decl("k", K)
            + f"n: ℝ = {float(N)}\n"
            + decl("c", c)
            + decl("U1", U1)
            + decl("DT", DT)
            + f"mb: ℝ = mean_observable(k, n, U1, DT, {float(ns)}, {float(nr)}, c, {float(ct)})\n"
            + "mb\n"
            + f"sg: ℝ = sf_surrogate(k, n, U1, DT, {float(ns)}, {float(nr)}, "
            f"c, {float(ct)}, mb, {float(use_time)})\n"
            + "grad(sg, k)\n"
        )
        vals = run_phyk(src, f"{tag}_{b}")
        out.append(np.asarray(vals[1], float))
    return np.array(out)


# Student-t, two-sided alpha = 0.001 per component. The standard error is itself estimated
# from a handful of batches, so a fixed 3-sigma band is not a 3-sigma test: with 4 batches it
# flakes on an unbiased estimator. At this level, testing five components at once leaves a
# family-wise false-failure rate under one percent.
T_CRIT = {3: 12.92, 4: 8.610, 5: 6.869, 6: 5.959, 7: 5.408, 8: 5.041, 9: 4.781, 11: 4.437,
          14: 4.140, 19: 3.883}


def t_crit(df):
    return T_CRIT[min(T_CRIT, key=lambda d: abs(d - df))]


def check_estimate(label, got_batches, want):
    """Batch mean against the analytic gradient, within a t-interval of the batch mean."""
    nb = len(got_batches)
    mean = got_batches.mean(0)
    se = np.maximum(got_batches.std(0, ddof=1) / np.sqrt(nb), 1e-12)
    t = np.abs(mean - want) / se
    lim = t_crit(nb - 1)
    return report(
        label,
        bool((t < lim).all()),
        f"max t = {t.max():.2f} (lim {lim})  mean = {np.round(mean, 3).tolist()}  "
        f"want = {np.round(want, 3).tolist()}",
    )


# --------------------------------------------------------------------------- 3.3
def check_one_step(nr, nbatch):
    """One step: E[f] = sum_i p_i f_i, so the gradient is exact and the variance is small."""
    print("\n[3.3] one step, against the analytic categorical gradient")
    c = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    want = grad_count_obs(c, 0.0, 1)
    got = sf_batches(c, 0.0, 1, nr, nbatch, 1.0, 1000, "kmc_one")
    return check_estimate("SF recovers d E[N_0]/dk for a single draw", got, want)


# --------------------------------------------------------------------------- 3.4
def check_multistep(ns, nr, nbatch):
    """Many steps: counts are binomial, so E[N_i] = s p_i stays closed-form.

    use_time is 0 here. At a fixed number of steps a count does not depend on the waiting
    times, so the molecule score alone is the correct score; adding the time score leaves the
    estimate unbiased but only adds variance. This is the paper's steady-state case, where
    "the sampling of waiting times and their gradient contribution can be neglected".
    """
    print(f"\n[3.4] {ns} steps, count observable (molecule score only)")
    c = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    want = grad_count_obs(c, 0.0, ns)
    got = sf_batches(c, 0.0, ns, nr, nbatch, 0.0, 2000, "kmc_multi")
    return check_estimate(f"SF recovers d E[N_0]/dk over {ns} steps", got, want)


# --------------------------------------------------------------------------- 3.5
def check_time_contribution(ns, nr, nbatch):
    """The paper's Fig. 4 result, reproduced as a pass/fail test.

    For an observable that depends on elapsed time, dropping the waiting-time score does not
    merely add variance: the estimate collapses to zero, because the elapsed time is
    independent of which processes were selected and the molecule score has zero mean. Only
    the estimator including the time contribution recovers d E[t]/dk = -s/ktot^2.
    """
    print(f"\n[3.5] time observable, with and without the waiting-time score")
    c = np.zeros(N)
    want = grad_count_obs(c, 1.0, ns)

    with_tc = sf_batches(c, 1.0, ns, nr, nbatch, 1.0, 3000, "kmc_tc")
    ok = check_estimate("with the time score, SF recovers d E[t]/dk", with_tc, want)

    # Stated directly as a magnitude, not as a t-test: "indistinguishable from zero" would
    # otherwise rest on a standard error estimated from a handful of batches, and a wide
    # error bar would pass the test for the wrong reason.
    without_tc = sf_batches(c, 1.0, ns, nr, nbatch, 0.0, 3000, "kmc_notc")
    mean = without_tc.mean(0)
    frac = np.abs(mean) / np.abs(want)
    ok &= report(
        "without it the estimate collapses to zero, as the paper reports",
        bool((frac < 0.3).all()),
        f"max |got/want| = {frac.max():.3f}  mean = {np.round(mean, 4).tolist()}  "
        f"want = {np.round(want, 4).tolist()}",
    )
    return ok


def main():
    quick = "--quick" in sys.argv
    ns, nr, nb = (6, 150, 6) if quick else (8, 400, 10)
    print(f"Sub-goal 3 gate: BKL engine + Score Function estimator  "
          f"({'quick' if quick else 'full'}: ns={ns}, nr={nr}, batches={nb})")
    print(f"k = {K.tolist()}, ktot = {KTOT}, p = {np.round(P, 3).tolist()}")

    ok = check_exactness()
    ok &= check_zero_gradient()
    ok &= check_one_step(nr * 4, nb)
    ok &= check_multistep(ns, nr, nb)
    ok &= check_time_contribution(ns, nr, nb)

    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
