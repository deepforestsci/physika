from ase import Atoms
from ase.mep import NEB
from ase.optimize import FIRE
from mace.calculators import mace_mp

calc = mace_mp(model="medium-mpa-0", default_dtype="float64")

# ammonia, and the same molecule turned inside out
start = Atoms("NH3", [[0, 0, 0], [0.94, 0, 0.38], [-0.47, 0.814, 0.38], [-0.47, -0.814, 0.38]])
end = start.copy()
end.positions[0, 2] = 0.76

for atoms in (start, end):               # relax both ends
    atoms.calc = calc
    FIRE(atoms).run(fmax=0.02)

images = [start] + [start.copy() for _ in range(7)] + [end]
for atoms in images:
    atoms.calc = calc

neb = NEB(images, allow_shared_calculator=True)
neb.interpolate("idpp")                  # fill in the images between the ends
FIRE(neb, trajectory="neb.traj").run(fmax=0.05, steps=200)

E = [atoms.get_potential_energy() for atoms in images]
print("barrier:", max(E) - E[0], "eV")
