"""wildfire_sim: 2-D wildfire spread with the Module 05 ADI + Thomas solver.

    solver.py      Thomas algorithm and ADI (the course method)
    fire_model.py  the fire PDE, initial/boundary conditions and the time loop
    landscape.py   terrain slope and vegetation
    geodata.py     optional download of real elevation and land cover
"""
from .solver import TDMAsolver, TDMAsolver_batch, build_adi_coefficients, adi_step
from .fire_model import FireModel, FireParams, combustion_step
from .landscape import make_preset, make_vegetation, hillshade, PRESETS, VEG_CLASSES, VEG_PRESETS
