"""Gate for the sub-goal 2 boundary: molecules.json must drive the real Physika Graph.

Two halves. The first delegates to `export_molecules.py --check`, which re-derives every
stored field from RDKit. The second is the claim that matters: a molecule needs no new
Physika code, because its adjacency feeds the lattice's own Graph class and species
weights unchanged. Both halves have to pass for the format to be worth anything.

    PYTHONPATH=/home/ary2260/Work/DeepChem-Materials \\
      ~/miniconda3/envs/pymol_env/bin/python verify_molecules.py
"""

import sys

import numpy as np

import export_molecules
import molecules
from verify_lattice import report, run_phyk

SPECIES = export_molecules.SPECIES
CODE = export_molecules.CODE


def lit1(v):
    return "[" + ", ".join(f"{float(x)}" for x in v) + "]"


def lit2(M):
    return "[" + ", ".join(lit1(row) for row in M) + "]"


def check_format():
    """export_molecules.py --check: the stored graph against a fresh RDKit derivation."""
    print("\n[2.1] molecules.json against RDKit and the loader")
    failures = export_molecules.check(export_molecules.DEFAULT_OUT)
    return report("export_molecules.py --check", failures == 0, f"{failures} failures")


def check_graph_reuse():
    """Each molecule through Graph, against RDKit-independent expectations from B and Y.

    The driver imports only Graph and the two species weights, so this also re-confirms
    that nothing it touches needs a helper the importer did not name.
    """
    print("\n[2.2] molecular graph through the lattice Graph class  [v2]")
    ok = True

    for m in molecules.load():
        na = m.n_atoms
        B = m.B.numpy().astype(float)
        Y = m.one_hot().numpy().astype(float)
        present = [c for c in range(len(SPECIES)) if m.counts[c] > 0]

        probes = "".join(f"g.count_nn(spec_weight(Y, {float(c)}))\n" for c in present)
        src = (
            "from lattice_v2 import Graph, term0_weight, spec_weight\n\n"
            f"B: ℝ[{na},{na}] = {lit2(B)}\n"
            f"Y: ℝ[{na},{len(SPECIES)}] = {lit2(Y)}\n\n"
            f"g: Graph = Graph(B, B, {float(na)})\n"
            "g.coordination_nn()\n"
            "term0_weight(Y)\n"
            "g.count_nn(term0_weight(Y))\n" + probes
        )
        vals = [np.asarray(v, float) for v in run_phyk(src, f"mol_{abs(hash(m.smiles)):x}")]
        deg, t0, n_t0 = vals[0], vals[1], vals[2]
        per_species = vals[3:]

        tag = f"{m.smiles:<12}"
        ok &= report(
            f"{tag} coordination_nn == RDKit degree",
            np.array_equal(deg, m.degrees().numpy()),
            f"got {deg.tolist()}",
        )
        # anchor == 1 - term0_weight(Y): the identity that lets the molecule reuse the
        # lattice's weights. Exact here because a molecule holds no vacancies.
        ok &= report(
            f"{tag} 1 - term0_weight(Y) == anchor",
            np.array_equal(1.0 - t0, m.anchor.numpy()),
            f"got {(1.0 - t0).tolist()}",
        )
        ok &= report(
            f"{tag} count_nn(term0) == H/Cl neighbours",
            np.array_equal(n_t0, B @ (Y[:, CODE["H"]] + Y[:, CODE["Cl"]])),
            f"got {n_t0.tolist()}",
        )
        for c, got in zip(present, per_species):
            ok &= report(
                f"{tag} count_nn(spec {SPECIES[c]}) == B @ Y[:,{c}]",
                np.array_equal(got, B @ Y[:, c]),
                f"got {got.tolist()}",
            )
        # Every bond is accounted for: summing the per-species neighbour counts over the
        # species actually present must reproduce the degree.
        ok &= report(
            f"{tag} per-species counts sum to the degree",
            np.array_equal(sum(per_species), deg),
            f"got {sum(per_species).tolist()}",
        )
    return ok


def main():
    print("Sub-goal 2 gate: SMILES -> molecular graph -> Physika Graph")
    ok = check_format()
    ok &= check_graph_reuse()
    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
