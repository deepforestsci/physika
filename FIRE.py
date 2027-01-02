from ase.build import bulk
from mace.calculators import mace_mp
from ase.optimize import FIRE

atoms = bulk("Si", cubic=True)
atoms.rattle(0.1)
atoms.calc = mace_mp(model="medium-mpa-0", default_dtype="float64")

FIRE(atoms, trajectory="relax.traj").run(fmax=0.05)
