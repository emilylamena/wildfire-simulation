"""Combustion / fuel-depletion feedback (the reaction part of the operator split).

Within one reaction sub-step of length dt:

    burning   = (phi > T_ign) and (F > 0)
    dF/dt     = -r(x,y)            where burning   (linear consumption: F reaches 0)
    Q(x,y)    = H * |dF/dt|        heat source fed back into the temperature  [degC/s]
    cooling   : dphi/dt = -lam (phi - T_amb)   (Newtonian loss, applied everywhere)

Fuel is consumed at a constant rate r while a cell burns, so a cell with initial
load F0 burns for F0/r seconds and releases H*F0 degC of heat in total. Once
F = 0 the cell can no longer burn: it becomes part of the charred perimeter and
its temperature relaxes back toward ambient by diffusion, advection and cooling.

The cooling term is integrated exactly (exponential decay), so the reaction
step is unconditionally stable for any dt.
"""
import numpy as np


def combustion_step(phi, F, r, H, T_ign, T_amb, lam, dt):
    '''Advance fuel and temperature through one reaction sub-step (in place).
    input:
        phi   : temperature [degC], array (ny, nx)
        F     : relative fuel load [-] (0 = none, 1 = dense timber), array (ny, nx)
        r     : fuel burn rate [1/s], scalar or array (ny, nx)
        H     : heat yield, temperature rise per unit fuel burned [degC]
        T_ign : ignition temperature [degC]
        T_amb : ambient temperature [degC]
        lam   : radiative/convective cooling rate [1/s]
        dt    : sub-step length [s]
    output:
        Q : mean heat source over the sub-step [degC/s], array (ny, nx)
    '''
    burning = (phi > T_ign) & (F > 0.0)
    dF = np.where(burning, np.minimum(F, r * dt), 0.0)
    F -= dF
    np.maximum(F, 0.0, out=F)          # guard against round-off
    Q = H * dF / dt
    phi += H * dF
    if lam > 0:
        phi -= T_amb
        phi *= np.exp(-lam * dt)
        phi += T_amb
    return Q
