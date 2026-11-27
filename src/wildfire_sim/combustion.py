"""Combustion / fuel-depletion feedback (the "reaction" part of the operator split).

Every cell is treated independently: this step has no spatial derivatives,
which is why it can be split off from the ADI transport solve.

Within one reaction sub-step of length dt (model.py uses dt/2 twice per step):

    burning   = (phi > T_ign) and (F > 0)            ignition criterion
    dF/dt     = -r(x,y)        where burning           linear fuel consumption
    Q(x,y)    = H * |dF/dt|    heat released [degC/s]  (the feedback term)
    dphi/dt   = Q - lam (phi - T_amb)                  heat release + cooling

Why LINEAR consumption (dF/dt = -r rather than -r F)?
    With dF/dt = -r F the fuel would only approach 0 exponentially and never
    reach it. With a constant rate a cell with load F0 burns for exactly
    F0 / r seconds, then F = 0 exactly. That gives a sharp, permanent "charred"
    mask, and the total heat released per cell is exactly H * F0.

How it is integrated (EXACTLY, for any dt):
    In a burning cell the fuel lasts tau = min(dt, F / r) more seconds. Over the
    sub-step the cell therefore obeys
        dphi/dt = H r - lam (phi - T_amb)    for 0 < t < tau   (burning)
        dphi/dt =     - lam (phi - T_amb)    for tau < t < dt  (burned out)
    Both pieces are linear ODEs with constant coefficients, so the exact solution
    at the end of the sub-step is
        phi(dt) = T_amb + (phi - T_amb) e^{-lam dt}
                  + (H r / lam) (1 - e^{-lam tau}) e^{-lam (dt - tau)}
    (and phi + H r tau when lam = 0). The fuel update F_new = F - r tau is also
    exact. Because the update is exact it is stable for every dt (an explicit
    Euler step would need lam * dt < 2). The only approximation left is the
    ignition test (phi > T_ign) being checked once per sub-step.
    The verification notebook (section 4) checks this against the analytical
    solution to round-off.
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
    r = np.broadcast_to(np.asarray(r, dtype=float), phi.shape)
    ## . . 1) Which cells burn? Hot enough AND still have fuel.
    burning = (phi > T_ign) & (F > 0.0) & (r > 0.0)
    ## . . 2) Fuel burned this sub-step: r*dt, but never more than what is left
    dF = np.where(burning, np.minimum(F, r * dt), 0.0)
    ## . . burn duration inside this sub-step, tau = dF / r  (0 <= tau <= dt)
    tau = np.where(burning, dF / np.where(r > 0, r, 1.0), 0.0)
    F -= dF
    np.maximum(F, 0.0, out=F)          # guard against round-off
    ## . . 3) Heat source (the feedback): mean Q over the sub-step [degC/s]
    Q = H * dF / dt
    ## . . 4) Exact update: cooling over the whole sub-step + heat released
    ## . .    during the burning interval [0, tau], itself cooled afterwards
    if lam > 0:
        heat = (H * r / lam) * (1.0 - np.exp(-lam * tau)) * np.exp(-lam * (dt - tau))
        phi -= T_amb
        phi *= np.exp(-lam * dt)
        phi += T_amb + heat
    else:
        phi += H * dF
    return Q
