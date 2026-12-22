"""SMILES -> molecular graph exporter: the RDKit side of the sub-goal 2 boundary.

RDKit runs here, once, offline. It writes molecules.json, which is the only thing the
Physika side ever reads, so no Physika driver needs RDKit at all.

Mirrors three call sites in the reference (epitaxy_suite):
  epitaxy.py:311-322  mass and per-element counts, via MolFromSmiles + AddHs
  epitaxy.py:442-453  the same, duplicated on EpitaxyProcessSetting
  lkmc.py:527-531     symbols, adjacency and valid_indices, in _get_cached_precursor

What is deliberately dropped: bond order and 3D coordinates. The reference builds its
adjacency from GetNeighbors and never consults either, so `C#C` and `C=C` enter the model
as plain edges. 3D placement comes from the lattice, not from a conformer.

Usage
-----
    python export_molecules.py                 # write molecules.json for the default set
    python export_molecules.py --check         # re-derive from RDKit and verify the file
    python export_molecules.py --smiles "CCl" "[SiH4]"
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Species coding, shared with lattice_v2.phyk. X is the vacancy pseudo-element and never
# occurs in a molecule, so index 0 is reserved and always counts zero.
SPECIES = ("X", "Si", "Ge", "C", "H", "Cl")
CODE = {s: i for i, s in enumerate(SPECIES)}

# T0 = {H, Cl}. An anchor is any atom outside it: the `valid_indices` of lkmc.py:530, the
# atoms the embedding search is allowed to start from.
PASSIVANTS = ("H", "Cl")

# The two epitaxy defaults (epitaxy.py:371-372) plus the carbon baseline from
# molecules_22.jsonl. Between them they cover every species the lattice can hold.
DEFAULT_SMILES = ("[GeH4]", "[SiH4]", "C[SiH3]")

FORMAT = "physika-mat/molecule-graph"
VERSION = 1
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "molecules.json"


def build_record(smiles):
    """One molecule's graph, as the exported record.

    Raises on anything the lattice cannot represent, rather than coercing it: an unknown
    element would otherwise land on code 0 and enter the simulation as a vacancy.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)

    atoms = list(mol.GetAtoms())
    for pos, atom in enumerate(atoms):
        if atom.GetIdx() != pos:
            raise AssertionError(f"{smiles!r}: GetIdx {atom.GetIdx()} is not position {pos}")

    symbols = [atom.GetSymbol() for atom in atoms]
    unknown = sorted(set(symbols) - set(SPECIES))
    if unknown:
        raise ValueError(f"{smiles!r}: no species code for {unknown}; coding is {list(SPECIES)}")
    if "X" in symbols:
        raise ValueError(f"{smiles!r}: X is the vacancy pseudo-element, not a real atom")

    # Adjacency from GetNeighbors, as the reference does, then stored as the upper-triangular
    # edge list so the file stays readable; the loader densifies it.
    adj = {atom.GetIdx(): sorted(n.GetIdx() for n in atom.GetNeighbors()) for atom in atoms}
    bonds = sorted((p, q) for p, nbrs in adj.items() for q in nbrs if p < q)

    counts = [0] * len(SPECIES)
    for sym, k in Counter(symbols).items():
        counts[CODE[sym]] = k

    return {
        "smiles": smiles,
        "n_atoms": len(atoms),
        "symbols": symbols,
        "Z": [CODE[s] for s in symbols],
        "bonds": [list(b) for b in bonds],
        "anchor": [0 if s in PASSIVANTS else 1 for s in symbols],
        "mass": Descriptors.MolWt(mol),
        "counts": counts,
        "n_rings": mol.GetRingInfo().NumRings(),
    }


_SCALAR_ARRAY = re.compile(r"\[\s+([^][{}]*?)\s+\]")
_ARRAY_OF_ARRAYS = re.compile(r"\[\s+((?:\[[^][]*\],?\s*)+)\]")


def dumps(doc):
    """json.dumps with one-line arrays, so a record is readable at a glance.

    indent=2 alone puts every integer on its own line, which buries an 8-atom molecule in
    60 lines. Collapsing scalar arrays, then arrays of those, keeps the nesting that
    matters and drops the nesting that does not. Still ordinary JSON.
    """
    text = json.dumps(doc, indent=2)
    for pattern in (_SCALAR_ARRAY, _ARRAY_OF_ARRAYS):
        text = pattern.sub(lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    json.loads(text)
    return text


def export(smiles_list, out_path):
    """Write the molecule file. Deterministic: no timestamp, so re-running is a no-op diff."""
    import rdkit

    doc = {
        "format": FORMAT,
        "version": VERSION,
        "species": list(SPECIES),
        "passivants": list(PASSIVANTS),
        "rdkit_version": rdkit.__version__,
        "notes": (
            "Atom order is RDKit's after AddHs: heavy atoms in SMILES order, then hydrogens. "
            "Indices are meaningful only within a record. Bond order and 3D coordinates are "
            "not exported; the reference model uses neither."
        ),
        "molecules": [build_record(s) for s in smiles_list],
    }
    out_path.write_text(dumps(doc) + "\n")
    return doc


def check(path):
    """Re-derive every field from RDKit and compare against the file, then against the loader.

    Returns the number of failures. Covers the coding, the adjacency against GetBonds and
    GetDegree, connectivity (which the embedding search assumes), and the loader's tensors.
    """
    from rdkit import Chem

    import molecules

    doc = json.loads(path.read_text())
    n_checks = 0
    failures = []

    def ok(cond, label):
        nonlocal n_checks
        n_checks += 1
        if not cond:
            failures.append(label)

    ok(doc["format"] == FORMAT, f"format is {doc['format']!r}")
    ok(doc["version"] == VERSION, f"version is {doc['version']!r}")
    ok(doc["species"] == list(SPECIES), "species table differs from this script's")

    loaded = {m.smiles: m for m in molecules.load(path)}

    for rec in doc["molecules"]:
        smiles = rec["smiles"]
        tag = f"{smiles}:"
        fresh = build_record(smiles)
        ok(fresh == rec, f"{tag} record does not reproduce from RDKit")

        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        na = rec["n_atoms"]
        ok(na == mol.GetNumAtoms(), f"{tag} n_atoms")
        ok(rec["Z"] == [CODE[s] for s in rec["symbols"]], f"{tag} Z does not match symbols")
        ok(rec["counts"][CODE["X"]] == 0, f"{tag} nonzero X count")
        ok(sum(rec["counts"]) == na, f"{tag} counts do not sum to n_atoms")
        ok(
            rec["anchor"] == [0 if s in PASSIVANTS else 1 for s in rec["symbols"]],
            f"{tag} anchor mask",
        )
        ok(any(rec["anchor"]), f"{tag} no anchor atom, so no embedding can start")

        # Adjacency, independently from GetBonds rather than GetNeighbors.
        want_edges = {
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
        }
        have_edges = {tuple(b) for b in rec["bonds"]}
        ok(have_edges == want_edges, f"{tag} edge set differs from GetBonds")
        ok(all(0 <= p < q < na for p, q in have_edges), f"{tag} malformed edge")

        deg = [0] * na
        for p, q in have_edges:
            deg[p] += 1
            deg[q] += 1
        ok(deg == [a.GetDegree() for a in mol.GetAtoms()], f"{tag} degrees differ from GetDegree")

        # Connectivity: _find_embedding walks the graph from one start atom, so a
        # disconnected precursor would be silently truncated.
        seen = {0}
        stack = [0]
        nbrs = {p: set() for p in range(na)}
        for p, q in have_edges:
            nbrs[p].add(q)
            nbrs[q].add(p)
        while stack:
            for nxt in nbrs[stack.pop()] - seen:
                seen.add(nxt)
                stack.append(nxt)
        ok(len(seen) == na, f"{tag} graph is disconnected")
        ok(rec["n_rings"] == len(have_edges) - na + 1, f"{tag} n_rings vs bonds - atoms + 1")

        # The loader's tensors.
        m = loaded[smiles]
        B = m.B
        ok(tuple(B.shape) == (na, na), f"{tag} loader B shape")
        ok(bool((B == B.T).all()), f"{tag} loader B not symmetric")
        ok(float(B.diagonal().abs().sum()) == 0.0, f"{tag} loader B has self-loops")
        ok(
            {(p, q) for p in range(na) for q in range(p + 1, na) if B[p, q] == 1} == want_edges,
            f"{tag} loader B edge set",
        )
        ok([int(d) for d in B.sum(1)] == deg, f"{tag} loader degrees")
        ok([int(z) for z in m.Z] == rec["Z"], f"{tag} loader Z")
        ok([int(a) for a in m.anchor] == rec["anchor"], f"{tag} loader anchor")
        ok([int(c) for c in m.counts] == rec["counts"], f"{tag} loader counts")

        Y = m.one_hot()
        ok(tuple(Y.shape) == (na, len(SPECIES)), f"{tag} one_hot shape")
        ok([int(y) for y in Y.sum(1)] == [1] * na, f"{tag} one_hot rows do not sum to 1")
        ok(
            [int(Y[p].argmax()) for p in range(na)] == rec["Z"],
            f"{tag} one_hot argmax is not Z",
        )
        # anchor = 1 - term0_weight(Y), the identity that lets the molecule reuse the
        # lattice's species weights unchanged.
        t0 = Y[:, CODE["H"]] + Y[:, CODE["Cl"]]
        ok(
            [int(1 - t) for t in t0] == rec["anchor"],
            f"{tag} anchor != 1 - term0_weight(Y)",
        )

    print(f"{n_checks} checks")
    print("failures:")
    for f in failures:
        print(f"  {f}")
    return len(failures)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smiles", nargs="+", metavar="S", help="SMILES to export")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON")
    ap.add_argument("--check", action="store_true", help="verify an existing file instead")
    args = ap.parse_args(argv)

    if args.check:
        return 1 if check(args.out) else 0

    doc = export(args.smiles or list(DEFAULT_SMILES), args.out)
    print(f"wrote {args.out}  ({len(doc['molecules'])} molecules, rdkit {doc['rdkit_version']})")
    for rec in doc["molecules"]:
        formula = "".join(
            f"{SPECIES[c]}{k}" for c, k in enumerate(rec["counts"]) if k
        )
        print(
            f"  {rec['smiles']:<12} {formula:<10} "
            f"{rec['n_atoms']:>2} atoms  {len(rec['bonds']):>2} bonds  "
            f"{sum(rec['anchor']):>2} anchors  {rec['mass']:>7.3f} g/mol"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
