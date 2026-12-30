"""Draw the final surface printed by an lkmc_run program: a PNG, and an .xyz for any 3D viewer.

    physika lkmc_demo.phyk | python render_lkmc.py NX NY [--gui]
"""

import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.build import diamond100
from ase.visualize import view
from ase.visualize.plot import plot_atoms

COLORS = {"Si": "#e8c06a", "Ge": "#3f8f5b", "C": "#303030", "H": "#ffffff", "Cl": "#8bd450"}
SPECIES = ["X", "Si", "Ge", "C", "H", "Cl"]

nx, ny = int(sys.argv[1]), int(sys.argv[2])
# The occupancy is the last list printed. A pasted copy may be broken across lines, even inside
# a number, so whitespace is dropped first.
text = re.sub(r"\s", "", sys.stdin.read())
occ = [int(float(v)) for v in re.findall(r"\[([-\d.,e+]+)\]∈", text)[-1].split(",")]

# Same site order as the twin: diamond100 stacks from the top, so the layer count matters.
atoms = diamond100("Si", (nx, ny, len(occ) // (nx * ny)), a=5.43, vacuum=0)
atoms.set_chemical_symbols([SPECIES[k] for k in occ])
atoms = atoms[[k > 0 for k in occ]]
atoms.info.clear()
atoms.write("lkmc_surface.xyz")

fig, axes = plt.subplots(1, 3, figsize=(14, 6))
for ax, (title, rot) in zip(axes, [("side", "-90x"), ("tilted", "-65x,-25y,0z"), ("top", "")]):
    plot_atoms(atoms, ax, rotation=rot, radii=[0.45 if s == "H" else 0.95 for s in atoms.symbols],
               colors=[COLORS[s] for s in atoms.symbols], show_unit_cell=0)
    ax.set_title(title)
    ax.set_axis_off()
present = [s for s in SPECIES if s in set(atoms.symbols)]
fig.legend([plt.Line2D([], [], marker="o", ls="", mfc=COLORS[s], mec="k", ms=11) for s in present],
           [f"{s} ({atoms.symbols.count(s)})" for s in present], loc="lower center", ncol=len(present), frameon=False)
fig.savefig("lkmc_surface.png", dpi=150, bbox_inches="tight")
print(f"{len(atoms)} atoms -> lkmc_surface.png, lkmc_surface.xyz")
if "--gui" in sys.argv:
    view(atoms)
