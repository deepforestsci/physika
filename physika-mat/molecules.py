"""Reader for molecules.json: the Physika side of the sub-goal 2 boundary.

Deliberately has no RDKit dependency. Everything chemical was settled by
export_molecules.py; this turns the stored graph into tensors and contains no chemistry
of its own, so a wrong number here can only be a transcription bug, not a modelling one.

The point of the format is that a molecule needs no new Physika code. Its adjacency is
structurally the same object as lattice adjacency, so

    Graph(*m.graph_args())

gives atom degree from `coordination_nn()` and typed-neighbour counts from `count_nn(w)`
with the lattice's own species weights. Two identities make that exact:

    anchor            == 1 - term0_weight(one_hot())      (molecules hold no vacancies)
    term0_weight(Y)   == term_weight(Y)                   (same reason: the X column is 0)

Usage
-----
    import molecules
    mols = molecules.load()
    m = molecules.get("C[SiH3]")
    Y = m.one_hot()
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import torch

FORMAT = "physika-mat/molecule-graph"
VERSION = 1
DEFAULT_PATH = Path(__file__).resolve().parent / "molecules.json"
DTYPE = torch.float32


@dataclass(frozen=True)
class Molecule:
    """One precursor's topological graph, in the lattice's species coding.

    smiles:   the SMILES it came from
    n_atoms:  atom count after explicit hydrogens
    symbols:  element symbol per atom, in RDKit's post-AddHs order
    Z:        ℝ[n_atoms] species code per atom
    B:        ℝ[n_atoms, n_atoms] adjacency, symmetric with zero diagonal
    anchor:   ℝ[n_atoms] 1 where the atom is not H or Cl
    mass:     molecular weight in g/mol
    counts:   ℝ[n_species] atom count per species code
    n_rings:  ring count; nonzero means the embedding search cannot represent it faithfully
    """

    smiles: str
    n_atoms: int
    symbols: Tuple[str, ...]
    Z: torch.Tensor
    B: torch.Tensor
    anchor: torch.Tensor
    mass: float
    counts: torch.Tensor
    n_rings: int

    def graph_args(self):
        """Arguments for the lattice's Graph class. A molecule has one bond shell, so the
        nearest-neighbour and full-shell adjacencies coincide."""
        return self.B, self.B, float(self.n_atoms)

    def one_hot(self, requires_grad=False):
        """ℝ[n_atoms, n_species] occupancy. Set requires_grad to make species learnable;
        soften it with soft_onehot in lattice_v2.phyk when a temperature is wanted."""
        Y = torch.zeros(self.n_atoms, self.counts.shape[0], dtype=self.B.dtype)
        Y[torch.arange(self.n_atoms), self.Z.long()] = 1.0
        return Y.requires_grad_(True) if requires_grad else Y

    def degrees(self):
        """Atom degree, the same number Graph.coordination_nn() returns."""
        return self.B.sum(1)


def _record_to_molecule(rec, n_species, dtype):
    na = rec["n_atoms"]
    B = torch.zeros(na, na, dtype=dtype)
    for p, q in rec["bonds"]:
        B[p, q] = 1.0
        B[q, p] = 1.0
    return Molecule(
        smiles=rec["smiles"],
        n_atoms=na,
        symbols=tuple(rec["symbols"]),
        Z=torch.tensor(rec["Z"], dtype=dtype),
        B=B,
        anchor=torch.tensor(rec["anchor"], dtype=dtype),
        mass=float(rec["mass"]),
        counts=torch.tensor(rec["counts"], dtype=dtype),
        n_rings=int(rec["n_rings"]),
    )


def load(path=DEFAULT_PATH, dtype=DTYPE):
    """Every molecule in the file, in export order."""
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: format is {doc.get('format')!r}, expected {FORMAT!r}")
    if doc.get("version") != VERSION:
        raise ValueError(f"{path}: version {doc.get('version')!r}, this reader handles {VERSION}")
    n_species = len(doc["species"])
    return [_record_to_molecule(r, n_species, dtype) for r in doc["molecules"]]


def species(path=DEFAULT_PATH):
    """The species table the file was written against, for checking it against a caller's."""
    return tuple(json.loads(Path(path).read_text())["species"])


@lru_cache(maxsize=None)
def _index(path, dtype):
    return {m.smiles: m for m in load(path, dtype)}


def get(smiles, path=DEFAULT_PATH, dtype=DTYPE):
    """One molecule by SMILES, as written. Exporting is the only way to add to the set."""
    index = _index(path, dtype)
    if smiles not in index:
        raise KeyError(
            f"{smiles!r} is not in {path}; "
            f"export it with: python export_molecules.py --smiles {smiles!r}"
        )
    return index[smiles]


if __name__ == "__main__":
    print(f"{'smiles':<12} {'atoms':>5} {'bonds':>5} {'anchors':>7} {'rings':>5} {'mass':>8}")
    for m in load():
        print(
            f"{m.smiles:<12} {m.n_atoms:>5} {int(m.B.sum() // 2):>5} "
            f"{int(m.anchor.sum()):>7} {m.n_rings:>5} {m.mass:>8.3f}"
        )
        print(f"{'':<12} Z={[int(z) for z in m.Z]}  degrees={[int(d) for d in m.degrees()]}")
