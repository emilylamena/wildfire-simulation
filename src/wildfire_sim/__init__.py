"""wildfire_sim: 2-D wildfire propagation with an ADI convection-diffusion solver
(GPGN436/536 Module 05 style) coupled to a fuel-depletion combustion feedback."""
from .thomas import TDMAsolver, TDMAsolver_batch
from .adi import (build_adi_coefficients, adi_step,
                  Solve_2D_Convection_Diffusion_variable_Thomas)
from .combustion import combustion_step
from .terrain import (Landscape, PRESETS, make_preset, parse_dem_text,
                      terrain_gradient, slope_degrees, hillshade)
from .vegetation import VEG_CLASSES, VEG_PRESETS, make_vegetation, parse_veg_text
from .model import FireModel, FireParams, M2_PER_ACRE, M2_PER_HECTARE

__version__ = "0.1.0"
