"""Ground-truth harness for lattice.phyk.

Builds the reference answer with ASE (and, where available, the reference System/Site
classes from dcmat) and diffs it against what lattice.phyk computes.

The Physika CLI has no return-values API, so a driver .phyk is generated per test, run,
and its printed values parsed back. Printed form is `<value> ∈ <type>`.

Usage:  ~/miniconda3/envs/pymol_env/bin/python verify_lattice.py
"""

import ast
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from ase.build import diamond100
from ase.neighborlist import neighbor_list

HERE = Path(__file__).resolve().parent
# The physika CLI installed next to the interpreter running this script.
PHYSIKA = Path(sys.executable).with_name("physika")
A_SI = 5.43

VALUE_RE = re.compile(r"^(.*?) ∈ (ℝ|ℕ|ℤ)(\[[0-9, ]*\])?$")

# v1 carries counts as ℕ and has no one-hot argument; v2 carries them as ℝ and takes Y.
IMPLS = {
    "v1": {"module": "lattice", "ct": "ℕ", "lit": lambda v: str(int(v)),
           "rc_nn": "2.352", "rc_all": "3.85", "avail": "site_available(pos, occ, A1, A2, ns, sli, depth)",
           "onehot": "", "extra_import": "one_hot"},
    "v2": {"module": "lattice_v2", "ct": "ℝ", "lit": lambda v: f"{float(v)}",
           "rc_nn": "3.095", "rc_all": "4.171", "avail": "site_available(pos, occ, Y, A1, A2, ns, sli, depth)",
           "onehot": "Y: ℝ[ns, 6] = hard_onehot(occ, ns, 6.0)\n", "extra_import": "hard_onehot"},
}


def decls(impl, pairs):
    """Emit `name: <ct> = <lit>` lines for integer-valued counts."""
    ct, lit = IMPLS[impl]["ct"], IMPLS[impl]["lit"]
    return "".join(f"{k}: {ct} = {lit(v)}\n" for k, v in pairs)


def run_phyk(source: str, tag: str):
    """Run a Physika source string, return the list of printed values."""
    path = HERE / f"_verify_{tag}.phyk"
    path.write_text(source)
    try:
        proc = subprocess.run(
            [str(PHYSIKA), path.name],
            cwd=HERE, capture_output=True, text=True, timeout=1800,
        )
    finally:
        path.unlink(missing_ok=True)

    values = []
    for line in proc.stdout.splitlines():
        m = VALUE_RE.match(line.strip())
        if m:
            values.append(ast.literal_eval(m.group(1)))
    if not values:
        sys.stdout.write(proc.stdout[-3000:])
        sys.stderr.write(proc.stderr[-3000:])
        raise RuntimeError(f"[{tag}] no values parsed from Physika output")
    return values


def ase_lattice(nx, ny, nz, a=A_SI):
    return diamond100(symbol="Si", size=(nx, ny, nz), a=a, vacuum=None, orthogonal=True)


def report(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}")
    return ok


# --------------------------------------------------------------------------- 1.1
def check_geometry(cases, impl="v1"):
    """build_pos / build_cell against ASE positions and cell."""
    print(f"\n[1.1] geometry: build_pos, build_cell  [{impl}]")
    allok = True
    mod = IMPLS[impl]["module"]
    for (nx, ny, nz) in cases:
        src = (
            f"from {mod} import build_pos, build_cell\n\n"
            + decls(impl, [("nx", nx), ("ny", ny), ("nz", nz)])
            + f"a: ℝ = {A_SI}\n\n"
            "build_cell(nx, ny, nz, a)\n"
            "build_pos(nx, ny, nz, a)\n"
        )
        H, P = run_phyk(src, f"geom_{impl}_{nx}_{ny}_{nz}")
        H = np.asarray(H, float)
        P = np.asarray(P, float)

        at = ase_lattice(nx, ny, nz)
        ref = at.positions
        d = A_SI / math.sqrt(2.0)

        shape_ok = P.shape == ref.shape
        # tolerance is float32 on a ~10 Å coordinate
        pos_ok = shape_ok and np.allclose(P, ref, atol=2e-5)
        cell_ok = (abs(H[0, 0] - nx * d) < 2e-5 and abs(H[1, 1] - ny * d) < 2e-5
                   and H[2, 2] > 0.0
                   and abs(H[0, 1]) + abs(H[0, 2]) + abs(H[1, 0]) < 1e-12)
        err = np.abs(P - ref).max() if shape_ok else float("nan")
        allok &= report(f"({nx},{ny},{nz}) N={len(ref)} positions", pos_ok,
                        f"max|Δ| = {err:.2e}")
        allok &= report(f"({nx},{ny},{nz}) cell diag", cell_ok)
    return allok


# --------------------------------------------------------------------------- 1.3
def ref_adjacency(at, rcut):
    """Dense 0/1 adjacency from ASE's neighbour list, PBC-aware."""
    s, d = neighbor_list("ij", at, cutoff=rcut)
    A = np.zeros((len(at), len(at)))
    A[s, d] = 1.0
    return A


def check_adjacency(cases, impl="v1"):
    """adjacency() against ase.neighborlist, both cutoffs.

    A dense pair-adjacency can hold at most one edge per (i,j), so it is only a faithful
    neighbour list when no pair has two periodic images inside the cutoff. That needs
    min(nx, ny) * a/sqrt(2) > 2 * rcut; for the 3.85 Å shell, 2d = 7.679 < 7.7 fails and
    3d = 11.519 > 7.7 passes, so nx, ny >= 3 is required. Below it the lattice interacts
    with its own image and the textbook coordination {10,12,16} collapses.
    """
    cfg = IMPLS[impl]
    print(f"\n[1.3] adjacency: NN ({cfg['rc_nn']} Å) and full shell ({cfg['rc_all']} Å)  [{impl}]")
    allok = True
    for (nx, ny, nz) in cases:
        src = (
            f"from {cfg['module']} import build_pos, build_cell, adjacency\n\n"
            + decls(impl, [("nx", nx), ("ny", ny), ("nz", nz), ("ns", nx * ny * nz)])
            + f"a: ℝ = {A_SI}\n"
            "pbc: ℝ[3] = [1.0, 1.0, 0.0]\n\n"
            "pos: ℝ[ns, 3] = build_pos(nx, ny, nz, a)\n"
            "H: ℝ[3,3] = build_cell(nx, ny, nz, a)\n\n"
            f"adjacency(pos, H, pbc, {cfg['rc_nn']}, ns)\n"
            f"adjacency(pos, H, pbc, {cfg['rc_all']}, ns)\n"
        )
        A1, A2 = (np.asarray(v, float) for v in run_phyk(src, f"adj_{impl}_{nx}_{ny}_{nz}"))
        at = ase_lattice(nx, ny, nz)
        R1, R2 = ref_adjacency(at, 2.352), ref_adjacency(at, 3.85)

        d = A_SI / math.sqrt(2.0)
        for A, R, label, rcut, textbook in ((A1, R1, "NN", 2.352, {2, 4}),
                                            (A2, R2, "full shell", 3.85, {10, 12, 16})):
            exact = A.shape == R.shape and np.array_equal(A, R)
            cn = set(np.unique(A.sum(axis=1)).astype(int)) if A.ndim == 2 else set()
            ref_cn = set(np.unique(R.sum(axis=1)).astype(int))
            n_diff = int(np.abs(A - R).sum()) if A.shape == R.shape else -1
            allok &= report(f"({nx},{ny},{nz}) {label} edge set", exact,
                            f"{n_diff} differing entries")
            allok &= report(f"({nx},{ny},{nz}) {label} CN matches ASE {sorted(cn)}",
                            cn == ref_cn, f"ASE gives {sorted(ref_cn)}")
            # textbook coordination only holds when no pair aliases through the boundary
            aliased = min(nx, ny) * d <= 2.0 * rcut
            if aliased:
                print(f"  note  ({nx},{ny},{nz}) {label}: L={min(nx,ny)*d:.3f} <= 2·rcut"
                      f"={2*rcut} — image aliasing expected, textbook CN "
                      f"{sorted(textbook)} not reachable in a dense adjacency")
            else:
                allok &= report(f"({nx},{ny},{nz}) {label} textbook CN", cn == textbook,
                                f"expected {sorted(textbook)}")
    return allok


# ----------------------------------------------------------------------- 1.4 / 1.5
CODE_TO_SYMBOL = {0: "X", 1: "Si", 2: "Ge", 3: "C", 4: "H", 5: "Cl"}


def build_reference_system(nx, ny, nz, codes, n_start_layers, depth):
    """The reference System, with occupancy forced to `codes`."""
    from dcmat.primitives.epitaxy_suite.lkmc import System

    at = ase_lattice(nx, ny, nz)
    at.info["start_layer_index"] = (n_start_layers - 1) * nx * ny
    for p, c in enumerate(codes):
        at[p].symbol = CODE_TO_SYMBOL[int(c)]
    return System(at, buried_empty_depth=depth)


def seeded_occupancy(nx, ny, nz, n_start_layers, seed=7):
    """Substrate Si, then a growth front of mixed species and vacancies above it."""
    rng = np.random.default_rng(seed)
    ns = nx * ny * nz
    nc = nx * ny
    codes = np.zeros(ns, dtype=int)
    codes[: n_start_layers * nc] = 1                      # Si substrate
    # two partially-grown layers: Si/Ge/C hosts plus H/Cl termination and vacancies
    front = slice(n_start_layers * nc, (n_start_layers + 2) * nc)
    codes[front] = rng.choice([0, 1, 2, 3, 4, 5], size=len(range(*front.indices(ns))),
                              p=[0.35, 0.25, 0.12, 0.08, 0.14, 0.06])
    return codes


def check_site_ops(cases, n_start_layers=3, depth=3.0, impl="v1"):
    """Occupancy, neighbour counts, heights and site_available vs the reference."""
    cfg = IMPLS[impl]
    print(f"\n[1.4/1.5] site + system ops vs reference System/Site  [{impl}] "
          f"(n_start_layers={n_start_layers}, buried_empty_depth={depth})")
    allok = True
    for (nx, ny, nz) in cases:
        ns = nx * ny * nz
        codes = seeded_occupancy(nx, ny, nz, n_start_layers)
        occ_lit = "[" + ", ".join(f"{float(c)}" for c in codes) + "]"
        sli = (n_start_layers - 1) * nx * ny

        emask_expr = ("spec_mask(occ, ns, 0.0)" if impl == "v1"
                      else "spec_weight(Y, 0.0)")
        mask_import = "spec_mask" if impl == "v1" else "spec_weight"
        src = (
            f"from {cfg['module']} import build_pos, build_cell, adjacency, coordination, "
            f"{mask_import}, neighbor_count, max_filled_z, column_top_z, surface_height_nm, "
            f"surface_width_nm, site_available, {cfg['extra_import']}\n\n"
            + decls(impl, [("nx", nx), ("ny", ny), ("nz", nz), ("ns", ns)])
            + f"a: ℝ = {A_SI}\n"
            f"sli: ℝ = {float(sli)}\ndepth: ℝ = {float(depth)}\n"
            "pbc: ℝ[3] = [1.0, 1.0, 0.0]\n"
            f"occ: ℝ[ns] = {occ_lit}\n\n"
            "pos: ℝ[ns, 3] = build_pos(nx, ny, nz, a)\n"
            "H: ℝ[3,3] = build_cell(nx, ny, nz, a)\n"
            f"A1: ℝ[ns, ns] = adjacency(pos, H, pbc, {cfg['rc_nn']}, ns)\n"
            f"A2: ℝ[ns, ns] = adjacency(pos, H, pbc, {cfg['rc_all']}, ns)\n"
            + cfg["onehot"]
            + f"emask: ℝ[ns] = {emask_expr}\n\n"
            "coordination(A2, ns)\n"
            "neighbor_count(A2, emask, ns)\n"
            "neighbor_count(A1, emask, ns)\n"
            "max_filled_z(pos, occ, ns)\n"
            "column_top_z(pos, occ, nx, ny, nz)\n"
            "surface_height_nm(pos, occ, nx, ny, nz)\n"
            "surface_width_nm(pos, occ, nx, ny, nz)\n"
            f"{cfg['avail']}\n"
        )
        vals = run_phyk(src, f"ops_{impl}_{nx}_{ny}_{nz}")
        (cn, nb_e, imm_e, zmax, tops, h_nm, w_nm, avail) = vals
        cn = np.asarray(cn, float)
        nb_e = np.asarray(nb_e, float)
        imm_e = np.asarray(imm_e, float)
        tops = np.asarray(tops, float)
        avail = np.asarray(avail, float)

        from dcmat.primitives.epitaxy_suite.lkmc import LatticeKMC
        sysref = build_reference_system(nx, ny, nz, codes, n_start_layers, depth)

        r_cn = np.array([s.coordination_number for s in sysref.sites], float)
        r_nb_e = np.array([len(s.empty_neighbors) for s in sysref.sites], float)
        r_imm_e = np.array([len(s.immediate_empty_neighbors) for s in sysref.sites], float)
        r_avail = np.array([1.0 if LatticeKMC.is_site_available(s) else 0.0
                            for s in sysref.sites], float)
        r_zmax = sysref.max_filled_z
        r_h, r_w = sysref.surface_height

        tag = f"({nx},{ny},{nz})"
        allok &= report(f"{tag} coordination_number", np.array_equal(cn, r_cn),
                        f"{int(np.abs(cn - r_cn).sum())} mismatched")
        allok &= report(f"{tag} empty_neighbors count", np.array_equal(nb_e, r_nb_e),
                        f"{int((nb_e != r_nb_e).sum())} sites differ")
        allok &= report(f"{tag} immediate_empty_neighbors", np.array_equal(imm_e, r_imm_e),
                        f"{int((imm_e != r_imm_e).sum())} sites differ")
        allok &= report(f"{tag} max_filled_z", abs(zmax - r_zmax) < 2e-5,
                        f"{zmax:.6f} vs {r_zmax:.6f}")
        allok &= report(f"{tag} surface_height_nm", abs(h_nm - r_h) < 2e-6,
                        f"{h_nm:.8f} vs {r_h:.8f}")
        allok &= report(f"{tag} surface_width_nm", abs(w_nm - r_w) < 2e-6,
                        f"{w_nm:.8f} vs {r_w:.8f}")
        n_bad = int((avail != r_avail).sum())
        allok &= report(f"{tag} site_available ({int(r_avail.sum())}/{ns} active)",
                        n_bad == 0, f"{n_bad} sites differ")
        if n_bad:
            bad = np.flatnonzero(avail != r_avail)[:8]
            for p in bad:
                print(f"        site {p}: code={codes[p]} ours={avail[p]} "
                      f"ref={r_avail[p]} nb_empty={nb_e[p]}/{cn[p]} imm_empty={imm_e[p]}")
    return allok


# ----------------------------------------------------------------------- 1.4 / 1.6
def check_update_and_sizez():
    """update_site against a numpy equivalent, si100_size_z against the reference formula."""
    print("\n[1.4/1.6] update_site, si100_size_z")
    nx, ny, nz, nsl = 3, 3, 5, 3
    ns = nx * ny * nz
    edits = [(30, 2.0), (0, 4.0), (ns - 1, 5.0), (26, 3.0)]
    size_cases = [(10.0, 3), (1.0, 2), (5.0, 4), (0.5, 1)]

    src = ("from lattice import init_occ, update_site, si100_size_z\n\n"
           f"nx: ℕ = {nx}\nny: ℕ = {ny}\nnz: ℕ = {nz}\nns: ℕ = {ns}\nnsl: ℕ = {nsl}\n"
           f"a: ℝ = {A_SI}\nbound: ℕ = 400\n\n"
           "occ0: ℝ[ns] = init_occ(nx, ny, nz, nsl)\n")
    prev = "occ0"
    for n, (p, sp) in enumerate(edits):
        src += f"occ{n+1}: ℝ[ns] = update_site({prev}, ns, {float(p)}, {sp})\n"
        prev = f"occ{n+1}"
    src += f"\n{prev}\n"
    for mh, nsl_i in size_cases:
        src += f"si100_size_z({mh}, {nsl_i}, a, bound)\n"

    vals = run_phyk(src, "upd")
    got_occ = np.asarray(vals[0], float)
    got_sz = [float(v) for v in vals[1:]]

    want = np.zeros(ns)
    want[: nsl * nx * ny] = 1.0
    for p, sp in edits:
        want[p] = sp

    ok = report("update_site chain (4 edits)", np.array_equal(got_occ, want),
                f"{int((got_occ != want).sum())} sites differ")

    for (mh, nsl_i), got in zip(size_cases, got_sz):
        ref = math.ceil(mh * 10.0 + (nsl_i - 1) * A_SI / 4.0)
        ok &= report(f"si100_size_z({mh}, {nsl_i}) = {int(got)}", int(got) == ref,
                     f"reference gives {ref}")
    return ok


def check_species_sets():
    """T = T0 u {X}, and T0 excludes vacancies (PDF eqs 2-3, and its Remark).

    Conflating the two is the silent failure the reference guards against by keeping
    TERMINATING_ATOMS = {H, X, Cl} separate from the literal {H, Cl} at nine call sites.
    """
    print("\n[1.4] species sets: T = {H,X,Cl} vs T0 = {H,Cl}  [v2]")
    src = ("from lattice_v2 import hard_onehot, term_weight, term0_weight, spec_weight\n\n"
           "ns: \u211d = 6.0\n"
           "occ: \u211d[6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]\n"
           "Y: \u211d[6,6] = hard_onehot(occ, ns, 6.0)\n\n"
           "term_weight(Y)\nterm0_weight(Y)\nspec_weight(Y, 0.0)\n")
    T, T0, X = (np.asarray(v, float) for v in run_phyk(src, "species"))
    # occupancy is one of each species, in code order X, Si, Ge, C, H, Cl
    want_T = np.array([1., 0., 0., 0., 1., 1.])
    want_T0 = np.array([0., 0., 0., 0., 1., 1.])
    ok = report("T = {H, X, Cl}", np.array_equal(T, want_T), f"got {T.tolist()}")
    ok &= report("T0 = {H, Cl}", np.array_equal(T0, want_T0), f"got {T0.tolist()}")
    ok &= report("T0 excludes vacancies", T0[0] == 0.0, f"T0[X] = {T0[0]}")
    ok &= report("T = T0 u {X}  (eq. 3)", np.array_equal(T - T0, X),
                 f"T - T0 = {(T - T0).tolist()}, X = {X.tolist()}")
    return ok


def check_graph_class():
    """Graph must work imported ALONE, and agree with the free functions.

    Its methods inline the column reshape precisely so that `from lattice_v2 import Graph`
    needs nothing else; a method that reached for a free helper would raise NameError at
    runtime with the type checker still clean, so this is worth a standing check.
    """
    print("\n[2.3] Graph class: standalone import + agreement with free functions  [v2]")
    A1 = np.array([[0., 1., 1., 0.], [1., 0., 0., 1.],
                   [1., 0., 0., 1.], [0., 1., 1., 0.]])
    A2 = np.array([[0., 1., 1., 1.], [1., 0., 1., 1.],
                   [1., 1., 0., 1.], [1., 1., 1., 0.]])
    w = np.array([1., 0., 1., 1.])

    def lit2(M):
        return "[" + ", ".join("[" + ", ".join(f"{v}" for v in row) + "]" for row in M) + "]"

    # deliberately imports Graph and NOTHING else
    src = ("from lattice_v2 import Graph\n\n"
           f"A1: \u211d[4,4] = {lit2(A1)}\n"
           f"A2: \u211d[4,4] = {lit2(A2)}\n"
           f"w: \u211d[4] = [{', '.join(str(v) for v in w)}]\n\n"
           "g: Graph = Graph(A1, A2, 4.0)\n"
           "g.coordination_nn()\ng.coordination_all()\n"
           "g.count_nn(w)\ng.count_shell(w)\n")
    cn1, cn2, c1, c2 = (np.asarray(v, float) for v in run_phyk(src, "graph"))

    ok = report("Graph imports with no other symbol", True)
    ok &= report("coordination_nn", np.array_equal(cn1, A1.sum(1)), f"got {cn1.tolist()}")
    ok &= report("coordination_all", np.array_equal(cn2, A2.sum(1)), f"got {cn2.tolist()}")
    ok &= report("count_nn matches A1 @ w", np.array_equal(c1, A1 @ w), f"got {c1.tolist()}")
    ok &= report("count_shell matches A2 @ w", np.array_equal(c2, A2 @ w), f"got {c2.tolist()}")
    return ok


def main():
    impls = [a for a in sys.argv[1:] if a in IMPLS] or ["v1", "v2"]
    geom_cases = [(2, 2, 4), (3, 3, 5), (3, 3, 8), (4, 3, 9)]
    adj_cases = [(2, 2, 4), (3, 3, 5)]
    ops_cases = [(3, 3, 5), (3, 3, 6), (3, 3, 9)]

    ok = True
    for impl in impls:
        print("\n" + "=" * 70 + f"\n  implementation: {impl}  ({IMPLS[impl]['module']}.phyk)\n"
              + "=" * 70)
        ok &= check_geometry(geom_cases, impl)
        try:
            ok &= check_adjacency(adj_cases, impl)
        except RuntimeError as exc:
            print(f"  SKIP  adjacency — {exc}")
            ok = False
        try:
            ok &= check_site_ops(ops_cases, impl=impl)
        except (RuntimeError, ImportError) as exc:
            print(f"  SKIP  site ops — {exc}")
            ok = False
    if "v2" in impls:
        ok &= check_species_sets()
        ok &= check_graph_class()
    if "v1" in impls:
        ok &= check_update_and_sizez()

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES PRESENT"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
