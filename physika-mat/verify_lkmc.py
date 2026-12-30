"""Gate for lkmc.phyk: the Physika lattice KMC against the dcmat classes it was ported from.

[1] catalogue  every event (kind, site, rate) of a set of states, against get_processes run by a
               new System and a new LatticeKMC over all sites, as at the start of a run
[2] lockstep   the reference driver with its own process cache, same uniforms: final occupancy,
               time, step count and result vector
[3] --stats    the reference driver entirely unpatched, over a few seeds
[4] NEB        lockstep again, with SiH4 energies from MACE paths put in by neb_lkmc.phyk

    PYTHONPATH=<DeepChem-Materials> python verify_lkmc.py [--stats]
"""

import builtins
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from dcmat.primitives.epitaxy_suite import epitaxy, lkmc, lkmc_rate_models as RM

from verify_kmc import decl, t_crit
from verify_lattice import report, run_phyk

NX = NY = 3
NS = NX * NY
N_START = 3
SPECIES = ["X", "Si", "Ge", "C", "H", "Cl"]
SMILES = ["[SiH4]", "[GeH4]", "C[SiH3]"]
CHANNELS = [["H", "Cl"], ["H", "H"], ["Cl", "Cl", "Si"], ["C"]]
RESULTS = ["growth_rate_nm_min", "ge_concentration", "c_concentration", "c_sub_concentration",
           "surface_height_nm", "surface_roughness_nm", "kmc_time_s", "steps_completed",
           "interstitial_carbon_count"]
BENCH = Path(epitaxy.__file__).parent / "benchmarks"

# One row of each benchmark dataset. pp is mTorr of [SiH4, GeH4, CH3SiH3].
BOZZO = dict(name="bozzo", weights="Bozzo_et_al_2000", temp_C=697.72, pp_h2=0.0, pp=(13.6, 0.0, 0.0))
VIVES = dict(name="vives", weights="Vives_et_al_2022", temp_C=550.0, pp_h2=10000.0, pp=(30.0, 1.8, 0.6551))
CRICH = dict(VIVES, pp=(20.0, 2.0, 20.0), temp_C=650.0)  # elsewhere no carbon turns interstitial
H2RICH = dict(BOZZO, pp_h2=10000.0, pp=(40.0, 0.0, 0.0))  # elsewhere H2 adsorption is too rare to run

# (condition, target nm, seed, layers, vacancy depth Å). The stacking phase is counted from the
# top layer, so the layer count is even and odd. The first run fills the lattice, the third
# sweeps vacancies, and the fifth also draws an outdated event, which fails.
CASES = [(BOZZO, 0.9, 1, 10, None), (VIVES, 0.6, 5, 11, None), (VIVES, 0.6, 5, 10, 3.0),
         (H2RICH, 0.5, 3, 11, None), (VIVES, 0.6, 100, 10, 1.4), (CRICH, 0.6, 100, 11, None)]
# SiH4 trials on the site above the bare slab, from estimated_adsorption_ebarr of dcmat with MACE
TRIALS = json.loads((Path(__file__).parent / "mace_reference.json").read_text())["barriers"]["e"]
FIELDS = ["E_intrinsic_forward", "E_desorption", "E_contact", "E_overall_apparent"]
RTOL = 2e-5  # rates are exponentials of up to ~35 evaluated in float32


# ---------------------------------------------------------------------- reference
def kind_of(p):
    if p.process_type == "cluster_adsorption":
        return SMILES.index(p.smiles)
    if p.process_type == lkmc.ClusterDesorptionProcess.process_type:
        return 10 + CHANNELS.index(p.atoms_list)
    return {"h2_adsorption": 20, "segregation_exchange": 30}[p.process_type]


def codes(atoms):
    return np.array([SPECIES.index(s) for s in atoms.get_chemical_symbols()])


@contextlib.contextmanager
def canonical(trace=None):
    """Patch the reference, at run time only, into the order the twin is defined in.

    Only orders change: the process cache keeps working as shipped. With a trace list, also
    append each step's (occupancy, events, runner) to it.
    """
    S, K = lkmc.System, lkmc.LatticeKMC
    sites0, avail0, proc0 = S.get_sites, K.get_available_sites, K.get_processes

    def get_sites(self, *a):  # neighbour lists in slot order: nearest first, then by (dz, dy, dx)
        sites = sites0(self, *a)
        for s in sites:
            for name in ("neighbors", "immediate_neighbors"):
                ids = getattr(s, name)
                v = self.ase_atoms.get_distances(s.id, ids, mic=True, vector=True).round(3)
                setattr(s, name, [ids[j] for j in np.lexsort([*v.T, (v**2).sum(1) > 6])])
        return sites

    def get_available_sites(self, sites):  # rescan in ascending order, not in set order
        return avail0(self, builtins.sorted(sites, key=lambda x: x.id))

    def get_processes(self, *a, **k):
        occ = codes(self.system.ase_atoms)
        ids, rates = proc0(self, *a, **k)
        procs = [self.process_manager.get_process_by_id(q) for q in ids]
        trace.append((occ, [(kind_of(p), p.site.id, r) for p, r in zip(procs, rates)], self))
        return ids, rates

    S.get_sites, K.get_available_sites = get_sites, get_available_sites
    # Ties go to the lowest site id, not to set order. lkmc.py calls sorted() only on (id, key)
    # pairs and min() only on segregation targets, so shadowing both builtins there is enough.
    lkmc.sorted = lambda it, key: builtins.sorted(builtins.sorted(it), key=key)
    lkmc.min = lambda ids, key: builtins.min(ids, key=lambda s: (round(key(s), 3), s))
    if trace is not None:
        K.get_processes = get_processes
    try:
        yield
    finally:
        S.get_sites, K.get_available_sites, K.get_processes = sites0, avail0, proc0
        del lkmc.sorted, lkmc.min


def run_ref(c, target, seed, layers, max_steps, depth=None):
    """The reference driver, its files in a temporary directory and its chatter dropped."""
    info = [epitaxy.smiles_to_info(s) if p > 0 else None for s, p in zip(SMILES, c["pp"])]
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        return epitaxy.UniversalSiGeCMultiSiteInterC_LKMC_SuperLattice(
            slab(layers), target, 0.0, c["pp_h2"], *c["pp"], c["temp_C"],
            str(BENCH / c["weights"] / "best_weights/weights.json"), *info, exp_dir=tmp,
            seed=seed, area_l=NX, n_steps=max_steps, buried_empty_depth=depth)


def slab(layers):
    """Not cut from a taller slab: ASE stacks from the top, so the bond directions depend on nz."""
    return lkmc.get_si_100_lattice_3d(NX, NY, (layers - 2.9) / 10, N_START)


def fresh_catalogue(occ, runner, depth):
    """Events of a state from a System and a LatticeKMC that have never seen another one."""
    at = slab(len(occ) // NS)
    at.set_chemical_symbols([SPECIES[int(o)] for o in occ])
    with canonical(trace := []), contextlib.redirect_stdout(io.StringIO()):
        system = lkmc.System(at, buried_empty_depth=depth)
        k = lkmc.LatticeKMC(system, runner.epi_atoms, runner.process_models, os.devnull, os.devnull,
                            NS, is_predict_rate=True)
        k.get_processes(k.get_available_sites(system.sites))
        k.close_logger()
    return trace[0][1]


# ------------------------------------------------------------------------ Physika
PROBE = """
def probe(occ: ℝ[n], lay: ℝ[n], col: ℝ[n], nx: ℝ, ny: ℝ, nz: ℝ, sli: ℝ, T: ℝ, pp: ℝ[3], ph2: ℝ, depth: ℝ, w: ℝ[q]): ℝ[z]:
    n: ℝ = nx * ny * nz
    top: ℝ[c] = zeros(4 * nx * ny)
    todo: ℝ[n] = zeros(n)
    watch: ℝ[n] = zeros(n)
    kind: ℝ[e] = zeros(6 * n)
    site: ℝ[e] = zeros(6 * n)
    base: ℝ[e] = zeros(6 * n)
    rate: ℝ[e] = zeros(6 * n)
    at: ℝ[e, 8] = zeros(6 * n, 8)
    out: ℝ[z] = zeros(18 * n + 1)
    nb: ℝ[n, 16] = get_sites(nx, ny, nz, shell_offsets())
    get_free_surface_site_ids(occ, col, top)
    lcut: ℝ = lay[max(top)] - depth / 1.3575
    ptot: ℝ = (ph2 + sum(pp)) * 0.001
    G: ℝ[4, 3] = gas_table(T, pp, ph2, w)
    for p: ℕ(n):
        todo[p] = 1.0
    ne: ℝ = get_processes(todo, watch, occ, nb, lay, col, top, nx, ny, nz, sli, lcut, T, w, G, kq_table(T, w, energies()), comp_index(), pair_masks(pair_class()), pair_table(), cluster_scores(), mol_species(), mol_bonds(), kind, site, base, at, 0.0)
    get_bkl_data(kind, base, rate, ne, nx * ny, T, ptot, G, w)
    out[0] = ne
    for o: ℕ(ne):
        out[3 * o + 1] = kind[o]
        out[3 * o + 2] = site[o]
        out[3 * o + 3] = rate[o]
    return out

"""


def imports():
    """Every function of every lkmc module: imports do not chain, so helpers are named too."""
    mods = [p for p in [*sorted(Path(__file__).parent.glob("lkmc*.phyk")), Path(__file__).parent / "neb_lkmc.phyk"]
            if p.stem != "lkmc_demo"]
    names = {p.stem: re.findall(r"^def (\w+)", p.read_text(), re.M) for p in mods}
    return "".join(f"from {m} import {', '.join(f)}\n" for m, f in names.items() if f)


def growth_args(c, depth):
    """Declarations shared by both generated programs."""
    return (f"T: ℝ = {c['temp_C'] + 273.15}\nph2: ℝ = {c['pp_h2']}\n" + decl("pp", c["pp"])
            + f"w: ℝ[30] = weights_{c['name']}()\ndepth: ℝ = {1e6 if depth is None else depth}\n")


def phyk_catalogues(c, states, depth):
    p = np.arange(len(states[0]))
    src = imports() + PROBE + growth_args(c, depth) + decl("lay", p // NS) + decl("col", p % (4 * NS))
    for j, occ in enumerate(states):
        src += decl(f"occ{j}", occ) + (f"probe(occ{j}, lay, col, {NX}.0, {NY}.0, {len(occ) / NS}, "
                                       f"{(N_START - 1.0) * NS}, T, pp, ph2, depth, w)\n")
    out = []
    for v in run_phyk(src, "lkmc_cat"):
        ev = np.array(v[1 : 1 + 3 * int(v[0])]).reshape(-1, 3)
        out.append([(int(k), int(p), r) for k, p, r in ev])
    return out


def phyk_run(c, target, seed, layers, max_steps, depth=None, extra=""):
    """lkmc_run on the uniforms the reference draws after np.random.seed(seed)."""
    U = np.random.RandomState(seed).random_sample(2 * max_steps)
    src = (imports() + "\n" + growth_args(c, depth) + decl("U", U)
           + f"occ: ℝ[{layers * NS}] = get_si_100_lattice_3d({NX}.0, {NY}.0, {layers}.0, {N_START}.0)\nEN = energies()\n{extra}"
           f"lkmc_run(occ, {NX}.0, {NY}.0, {layers}.0, {N_START}.0, T, pp, ph2, w, EN, {target}, "
           f"depth, U, {max_steps}.0)\nocc\n")
    *more, res, occ = run_phyk(src, "lkmc_run")
    return *map(np.array, more), np.array(res), np.array(occ).round().astype(int)


# -------------------------------------------------------------------------- gates
def drawn(trace, seed):
    """The event each reference step selected."""
    u = np.random.RandomState(seed).random_sample(2 * len(trace))[::2]
    cum = [np.cumsum([r for _, _, r in ev]) for _, ev, _ in trace]
    return [t[1][np.searchsorted(c, x * c[-1])] for t, c, x in zip(trace, cum, u)]


def pick_states(trace, n_random=1):
    """The bare slab, the richest and the last state of a run, and one offering each event kind;
    plus random fillings above the substrate, whose shells the short run does not visit."""
    kinds = [{k for k, _, _ in ev} for _, ev, _ in trace]
    chosen = {0, len(trace) - 1, max(range(len(trace)), key=lambda j: len(trace[j][1]))}
    for k in sorted(set().union(*kinds)):
        if not any(k in kinds[j] for j in chosen):
            chosen.add(next(j for j in range(len(trace)) if k in kinds[j]))
    states = [trace[j][0] for j in sorted(chosen)]
    rng = np.random.default_rng(0)
    for _ in range(n_random):
        occ = trace[0][0].copy()
        occ[N_START * NS : (N_START + 3) * NS] = rng.choice(5, size=3 * NS, p=[0.35, 0.3, 0.12, 0.08, 0.15])
        states.append(occ)
    return states


def check_catalogue(c, trace, depth):
    ok, states = True, pick_states(trace)
    print("  [1] catalogue")
    for occ, got in zip(states, phyk_catalogues(c, states, depth)):
        want = fresh_catalogue(occ, trace[0][2], depth)
        # atol: rates of 1e-52 underflow to 0 in float32
        bad = next((j for j, (g, r) in enumerate(zip(got, want))
                    if g[:2] != r[:2] or not np.isclose(g[2], r[2], rtol=RTOL, atol=1e-30)), None)
        if bad is None and len(got) != len(want):
            bad = min(len(got), len(want))
        detail = f"kinds {sorted({k for k, _, _ in want})}" if bad is None else (
            f"{len(got)} events; first difference at {bad}: got {got[bad:bad + 1]} want {want[bad:bad + 1]}")
        ok &= report(f"X/Si/Ge/C/H = {np.bincount(occ, minlength=5).tolist()}, {len(want)} events",
                     bad is None, detail)
    return ok


def check_lockstep(c, target, seed, layers, depth):
    """Returns (ok, trace)."""
    with canonical(trace := []):
        ref = run_ref(c, target, seed, layers, 600, depth)
    want, final = np.array([float(ref[k]) for k in RESULTS]), codes(ref["ase_atoms"])
    t0 = time.perf_counter()
    # Spare steps: Physika has to stop by itself.
    res, occ = phyk_run(c, target, seed, layers, len(trace) + 5, depth)
    print(f"  [2] lockstep, {time.perf_counter() - t0:.1f} s; {ref['break_condition']}\n"
          f"      events by kind {dict(sorted(Counter(k for k, _, _ in drawn(trace, seed)).items()))}, "
          f"of which {ref['sweeps_ok']} vacancy sweeps")
    same = report("final occupancy", (occ == final).all(), f"{(occ != final).sum()} sites differ")
    ok = same & report("step count", res[7] == want[7], f"got {res[7]:.0f} want {want[7]:.0f}")
    ok &= report("elapsed time", np.isclose(res[6], want[6], rtol=1e-4, atol=0), f"got {res[6]:.6g} want {want[6]:.6g}")
    ok &= report("result vector", np.allclose(res, want, rtol=1e-4, atol=1e-6),
                 f"max rel err {np.max(np.abs(res - want) / np.maximum(np.abs(want), 1e-6)):.1e}")
    if not same:
        first_divergence(c, target, seed, layers, depth, [t[0] for t in trace] + [final], trace)
    return ok, trace


def first_divergence(c, target, seed, layers, depth, occs, trace):
    """Bisect on the step budget for the first event after which the occupancies differ."""
    lo, hi = 0, len(trace)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        same = (phyk_run(c, target, seed, layers, mid, depth)[1] == occs[mid]).all()
        lo, hi = (mid, hi) if same else (lo, mid)
    got = phyk_run(c, target, seed, layers, hi, depth)[1]
    print(f"        first differing step {lo}: reference drew {drawn(trace, seed)[lo]}, changing sites "
          f"{np.flatnonzero(occs[lo] != occs[hi]).tolist()}; Physika changed {np.flatnonzero(occs[lo] != got).tolist()}")


def check_stats(c, target, layers, seeds):
    """Unpatched, the reference draws events in set order, so only averages can agree.

    A coarse check: with this few seeds the tolerance is about half the mean, or more."""
    print(f"\n[3] {c['name']}, {len(seeds)} seeds, unpatched reference")
    h0 = (N_START - 1) * 5.43 / 40

    def summary(r):
        return [(r[4] - h0) / r[7] * 1e3, r[1], r[2]]

    ref = np.array([summary([float(x[k]) for k in RESULTS])
                    for x in (run_ref(c, target, s, layers, 600) for s in seeds)])
    phy = np.array([summary(phyk_run(c, target, 1000 + s, layers, 400)[0]) for s in seeds])
    ok = True
    for name, a, b in zip(["height per event, pm", "Ge %", "C total %"], ref.T, phy.T):
        if a.any() or b.any():
            lim = t_crit(len(seeds) - 1) * np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / len(seeds))
            ok &= report(name, abs(a.mean() - b.mean()) < lim, f"reference {a.mean():.2f} ± {a.std(ddof=1):.2f}, "
                         f"Physika {b.mean():.2f} ± {b.std(ddof=1):.2f}, tolerance on the means {lim:.2f}")
    return ok


def check_neb(c, target, seed, layers):
    """A run on the trials above instead of the shipped ones, as set by neb_lkmc.phyk."""
    print("\n[4] SiH4 energies from NEB")
    system = lkmc.System(slab(layers), buried_empty_depth=None)  # sites only hold a weak reference to it
    surf = system[N_START * NS].get_surface()
    scaler, pca, km = RM.GLOBAL_ML_MODELS[("Si", "X")]
    soap = RM.get_soap_descriptors(surf, centers=[surf.info["surface_site_id"]], r_cut=3.85)
    k = RM.classify_point(pca.transform(scaler.transform(soap)), km, threshold=None)["cluster"]
    key = str((SMILES[0], ("Si", "X"), k))
    extra = (decl("lay", np.arange(layers * NS) // NS) + f"B: ℝ[{len(TRIALS)}, 4] = {[[t[f] for f in FIELDS] for t in TRIALS]}\n"
             f"s = surface_state(occ, get_sites({NX}.0, {NY}.0, {layers}.0, shell_offsets()), lay, {N_START * NS}.0, "
             f"{layers}.0, comp_index(), pair_masks(pair_class()), pair_table(), cluster_scores())\n"
             "t = set_energies(EN, 0.0, s, B)\nV = EN.reshape(3, 182, 3)\nV[0]\n")
    shipped = RM.e_diffs_data[key]
    with canonical(trace := []):
        plain = run_ref(c, target, seed, layers, 600)
        RM.e_diffs_data[key] = {f: [t[f] for t in TRIALS] for f in FIELDS}
        n = len(trace)
        try:
            ref = run_ref(c, target, seed, layers, 600)
            energy = RM.predict_adsorption_ediff(surf, RM.e_diffs_data, RM.surf_chem_results_paths, SMILES[0], True)
        finally:
            RM.e_diffs_data[key] = shipped
    table, res, occ = phyk_run(c, target, seed, layers, len(trace) - n + 5, extra=extra)
    want, before = (np.array([float(r[k]) for k in RESULTS]) for r in (ref, plain))
    ok = report("the trials change the run", not np.allclose(want, before, rtol=1e-3),
                f"cluster {k}; growth {before[0]:.3g} -> {want[0]:.3g} nm/min")
    # Growth alone cannot tell two high barriers apart
    ok &= report("energies of the median trial", np.allclose(table[k], energy, rtol=1e-6),
                 f"got {np.round(table[k], 3).tolist()} want {np.round(energy, 3).tolist()}")
    ok &= report("final occupancy", (occ == codes(ref["ase_atoms"])).all(), f"{want[7]:.0f} steps")
    return ok & report("result vector", np.allclose(res, want, rtol=1e-4, atol=1e-6),
                       f"max rel err {np.max(np.abs(res - want) / np.maximum(np.abs(want), 1e-6)):.1e}")


def main():
    ok = check_neb(VIVES, 0.6, 5, 10)
    for c, *run in CASES:
        print("\n{}: target {} nm, seed {}, {} layers, vacancy depth {}".format(c["name"], *run))
        good, trace = check_lockstep(c, *run)
        ok &= good & check_catalogue(c, trace, run[-1])
    if "--stats" in sys.argv:
        ok &= check_stats(BOZZO, 0.6, 10, range(6)) & check_stats(VIVES, 0.6, 10, range(6))
    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
