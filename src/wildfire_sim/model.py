r"""Coupled wildfire model: ADI convection-diffusion + fuel-depletion feedback.

This is the top-level simulation object. It owns the model parameters, the
initial and boundary conditions, and the time-stepping loop. It does not depend
on the user interface: it can be imported and run from a script or notebook
(see examples/run_example.py and notebooks/verification.ipynb).

==============================================================================
GOVERNING EQUATIONS
==============================================================================
Unknowns on a 2-D grid (x = east, y = north, both in metres):
    phi(x, y, t)  temperature                        [degC]
    F(x, y, t)    relative fuel load (1 = dense timber, 0 = nothing left)  [-]

Temperature: a convection-diffusion (parabolic) PDE with sources and sinks

    dphi/dt + v_eff . grad(phi) = div( kappa grad(phi) ) + Q - lam (phi - T_amb)
              \__ convection __/  \___ diffusion ___/   heat   cooling to
               (wind + slope)    (radiation/turbulence) release  ambient air

Fuel: an ODE in every cell (no spatial derivatives)

    dF/dt = -r(x,y)        while the cell burns: phi > T_ign AND F > 0
    dF/dt =  0             otherwise

Coupling (the feedback loop):
    Q = H * r   [degC/s]   while burning.  Burning fuel heats the cell; the heat
    spreads (diffusion + convection) to neighbours; once a neighbour exceeds
    T_ign it starts burning too. When F reaches 0 the source switches off for
    good, and the cell becomes part of the charred burned area.

So the fire front is a travelling wave of the coupled system. Its speed is
set by how fast heat diffuses/advects ahead (kappa, v_eff) versus how much heat
the fuel releases (H, r, F0).

==============================================================================
SPATIALLY VARYING COEFFICIENTS (terrain + vegetation)
==============================================================================
    v_eff = c_w * U_wind * wind_mult(veg) * w_hat  +  c_s * tan^2(theta) * n_up
    kappa = kappa_0 * kappa_mult(veg) * (1 + b_s * tan^2(theta))
    r     = r_0 * rate_mult(veg)
    F0    = F0(veg)                         (initial condition for F)

  w_hat : unit vector the wind blows TOWARD (direction slider is FROM)
  theta : terrain slope angle, tan(theta) = |grad z| (centered differences)
  n_up  : unit vector pointing uphill, grad z / |grad z|
The slope term follows Rothermel's (1972) tan^2(theta) slope factor. Flames on
a slope lean toward the uphill fuel and preheat it, so fronts run fast uphill
and slowly downhill.

==============================================================================
INITIAL AND BOUNDARY CONDITIONS
==============================================================================
  Initial:   phi(x, y, 0) = T_amb everywhere, then ignition kernels set
             phi = T_ignite inside discs of radius ignite_radius.
             F(x, y, 0) = F0(veg).
  Boundary:  Dirichlet phi = T_boundary (= T_amb) on all four domain edges.
             Heat that reaches the edge is removed (an open, far-field edge).

==============================================================================
TIME STEPPING: Strang operator splitting
==============================================================================
One step of length dt is

    1. reaction  dt/2   (combustion_step: fuel burn, heat release, cooling)
    2. transport dt     (adi_step: convection-diffusion, ADI + Thomas)
    3. reaction  dt/2

Splitting lets each part use the best method: the exact/explicit cell-wise
update for the stiff, switch-like combustion, and the unconditionally stable
implicit ADI solver for transport. The symmetric half/full/half ordering
(Strang) is second-order accurate in dt for smooth problems.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .adi import adi_step, build_adi_coefficients
from .combustion import combustion_step
from .terrain import make_preset, terrain_gradient
from .vegetation import fuel_fields, make_vegetation

M2_PER_ACRE = 4046.8564224
M2_PER_HECTARE = 1.0e4


@dataclass
class FireParams:
    """All model parameters, with units. Defaults give realistic spread rates:
    about 0.75 m/s in grass, 0.4 m/s in shrub and 0.25 m/s in timber with no
    wind or slope."""
    # --- main controls (sliders in the app)
    wind_speed: float = 6.0        # 10-m wind speed U_wind [m/s]
    wind_dir: float = 225.0        # direction wind blows FROM [deg clockwise from N]
    kappa: float = 5.0             # base effective thermal diffusivity kappa_0 [m^2/s]
    burn_rate: float = 0.005       # base fuel burn rate r_0 [1/s] (shrub burns out in ~140 s)
    # --- advanced physics
    T_ign: float = 300.0           # ignition temperature [degC]
    T_amb: float = 20.0            # ambient air temperature [degC] (initial condition)
    T_boundary: float = None       # Dirichlet value on the domain edges [degC] (None -> T_amb)
    heat_yield: float = 3000.0     # H: temperature rise per unit fuel burned [degC]
    cooling: float = 0.004         # lam: Newtonian cooling rate [1/s]
    wind_coupling: float = 0.04    # c_w: front advection per unit wind speed [-]
    slope_coeff: float = 0.6       # c_s: upslope advection at tan(theta)=1 [m/s]
    slope_kappa: float = 1.0       # b_s: slope preheating enhancement of kappa [-]
    scheme: str = "centered"       # convection stencil: 'centered' (Module 05) or 'upwind'
    # --- numerics / ignition
    dt: float = 1.0                # time step [s]
    T_ignite: float = 900.0        # temperature of an ignition kernel [degC]
    ignite_radius: float = 30.0    # ignition kernel radius [m]

    @property
    def T_edge(self):
        return self.T_amb if self.T_boundary is None else self.T_boundary

    def copy(self, **kw):
        d = asdict(self)
        d.update(kw)
        return FireParams(**d)


class FireModel:
    """Wildfire simulation on a Landscape (terrain.py) with a vegetation grid.

    Typical use:
        L = make_preset("Steep mountain ridge", width_m=1500, n=128)
        veg, _ = make_vegetation("Mixed (terrain-derived)", L)
        m = FireModel(L, veg, FireParams(wind_speed=8))
        m.ignite_preset("Center point")
        m.run(600)                       # simulate 600 s
        print(m.burned_area)             # [m^2]
    """

    def __init__(self, landscape=None, veg=None, params=None):
        self.params = params or FireParams()
        self.landscape = landscape or make_preset("Steep mountain ridge")
        if veg is None:
            veg, _ = make_vegetation("Mixed (terrain-derived)", self.landscape)
        self.set_landscape(self.landscape, veg)

    # ------------------------------------------------------------------ setup
    def set_landscape(self, landscape, veg):
        """Set the grid, terrain and vegetation, then rebuild fields and reset."""
        self.landscape = landscape
        self.veg = np.asarray(veg, dtype=np.int16)
        L = landscape
        self.dx, self.dy = L.dx, L.dy
        self.x, self.y = L.x, L.y
        ## . . Terrain slope from centered finite differences (terrain.py)
        self.dzdx, self.dzdy = terrain_gradient(L.z, L.dx, L.dy)
        ## . . tan^2(theta) = |grad z|^2, capped at 1.5 (~51 deg) so cliffs in
        ## . . real DEMs cannot produce unphysically large slope velocities
        self.tan2 = np.minimum(self.dzdx ** 2 + self.dzdy ** 2, 1.5)
        ## . . Per-cell fuel properties from the vegetation class table
        self.F0, self.kmult, self.rmult, self.wmult = fuel_fields(self.veg)
        self.update_fields()
        self.reset()

    def set_vegetation(self, veg):
        self.set_landscape(self.landscape, veg)

    def update_params(self, **kw):
        """Change parameters mid-run (e.g. a slider) without resetting the fire."""
        for k, v in kw.items():
            setattr(self.params, k, v)
        self.update_fields()

    def update_fields(self):
        """Recompute kappa(x,y), r(x,y), v_eff(x,y) and the ADI coefficients."""
        p = self.params
        ## . . Wind: the slider gives the direction the wind comes FROM, measured
        ## . . clockwise from north. It blows TOWARD dir+180, so the unit vector
        ## . . (east, north) is (-sin, -cos).
        th = np.radians(p.wind_dir)
        wx, wy = -np.sin(th), -np.cos(th)
        uw = p.wind_coupling * p.wind_speed * self.wmult     # [m/s], per cell
        ## . . Slope: upslope unit vector n = grad z / |grad z| (0 on flat cells)
        gmag = np.hypot(self.dzdx, self.dzdy)
        nx_up = np.where(gmag > 1e-9, self.dzdx / np.maximum(gmag, 1e-12), 0.0)
        ny_up = np.where(gmag > 1e-9, self.dzdy / np.maximum(gmag, 1e-12), 0.0)
        vs = p.slope_coeff * self.tan2                       # c_s tan^2(theta) [m/s]
        ## . . Effective advection velocity = wind part + slope part
        self.vx = uw * wx + vs * nx_up
        self.vy = uw * wy + vs * ny_up
        ## . . Diffusivity (with slope preheating) and burn rate per cell
        self.K = p.kappa * self.kmult * (1.0 + p.slope_kappa * self.tan2)
        self.r = p.burn_rate * self.rmult
        ## . . Tridiagonal coefficients depend only on K, v, dx, dy, dt:
        ## . . build them once here and reuse them every step
        self.coeffs = build_adi_coefficients(self.K, self.vx, self.vy,
                                             self.dx, self.dy, p.dt, p.scheme)

    def reset(self):
        """Initial conditions: ambient temperature and full fuel everywhere."""
        p = self.params
        self.t = 0.0
        self.phi = np.full(self.landscape.shape, p.T_amb, dtype=float)   # phi(x,y,0)
        self.F = self.F0.copy()                                            # F(x,y,0)
        self.Q = np.zeros_like(self.phi)
        self.history_t = [0.0]
        self.history_area = [0.0]
        self.history_active = [0.0]

    # ------------------------------------------------------------- ignition
    def ignite(self, x, y, radius=None):
        """Raise temperature to T_ignite inside a disc centred at (x, y) [m].
        Returns the number of cells heated."""
        r = self.params.ignite_radius if radius is None else radius
        r = max(r, 0.75 * max(self.dx, self.dy))      # at least ~one cell
        X = self.x[None, :]
        Y = self.y[:, None]
        mask = (X - x) ** 2 + (Y - y) ** 2 <= r ** 2
        self.phi[mask] = np.maximum(self.phi[mask], self.params.T_ignite)
        return int(mask.sum())

    def ignite_preset(self, name):
        """Named ignition patterns used by the app and the examples."""
        W, H = self.x[-1], self.y[-1]
        if name == "Center point":
            pts = [(0.5 * W, 0.5 * H)]
        elif name == "Upwind edge point":
            th = np.radians(self.params.wind_dir)   # wind comes FROM here
            pts = [(0.5 * W + 0.38 * W * np.sin(th), 0.5 * H + 0.38 * H * np.cos(th))]
        elif name == "West line (N-S)":
            return sum(self.ignite(0.15 * W, yy) for yy in np.linspace(0.3 * H, 0.7 * H, 9))
        elif name == "Three spot fires":
            pts = [(0.3 * W, 0.3 * H), (0.55 * W, 0.45 * H), (0.35 * W, 0.65 * H)]
        elif name == "Lowest valley point":
            z = self.landscape.z.copy()
            z[self.F0 <= 0] = np.inf                     # must have fuel
            z[:3, :] = z[-3:, :] = z[:, :3] = z[:, -3:] = np.inf   # not on the edge
            iy, ix = np.unravel_index(np.argmin(z), z.shape)
            pts = [(self.x[ix], self.y[iy])]
        else:
            raise ValueError(name)
        return sum(self.ignite(px, py) for px, py in pts)

    # ---------------------------------------------------------- time stepping
    def step(self, nsteps=1):
        """Advance nsteps time steps of length dt (Strang splitting, see above),
        then record the burned-area history once."""
        p = self.params
        Tb = p.T_edge                                   # Dirichlet boundary value
        for _ in range(nsteps):
            ## . . 1) reaction half-step: burn fuel, release heat, cool
            combustion_step(self.phi, self.F, self.r, p.heat_yield, p.T_ign,
                            p.T_amb, p.cooling, 0.5 * p.dt)
            ## . . 2) transport full step: convection-diffusion by ADI + Thomas
            adi_step(self.phi, self.coeffs, Tb, Tb, Tb, Tb)
            ## . . 3) reaction half-step (keeps Q of this step for display)
            self.Q = combustion_step(self.phi, self.F, self.r, p.heat_yield, p.T_ign,
                                     p.T_amb, p.cooling, 0.5 * p.dt)
            self.t += p.dt
        self.history_t.append(self.t)
        self.history_area.append(self.burned_area)
        self.history_active.append(self.active_area)

    def run(self, t_end, record_every=10):
        """Integrate until simulation time t_end [s], recording every few steps."""
        while self.t < t_end - 1e-9:
            n = min(record_every, int(np.ceil((t_end - self.t) / self.params.dt)))
            self.step(max(n, 1))
        return self

    # ------------------------------------------------------------ diagnostics
    @property
    def cell_area(self):
        return self.dx * self.dy                     # [m^2]

    @property
    def burned_mask(self):
        """Charred cells: had fuel, fuel now exhausted (F = 0)."""
        return (self.F0 > 0) & (self.F <= 0)

    @property
    def burning_mask(self):
        """Cells actively burning right now."""
        return (self.phi > self.params.T_ign) & (self.F > 0)

    @property
    def burned_area(self):
        return float(self.burned_mask.sum() * self.cell_area)          # [m^2]

    @property
    def active_area(self):
        return float(self.burning_mask.sum() * self.cell_area)         # [m^2]

    @property
    def effective_wind(self):
        """Domain-mean wind advection vector (vx, vy) [m/s] (without slope term)."""
        p = self.params
        th = np.radians(p.wind_dir)
        s = p.wind_coupling * p.wind_speed
        return -s * np.sin(th), -s * np.cos(th)

    def spread_rate(self, window=5):
        """Recent growth of burned area [m^2/s]."""
        n = min(window, len(self.history_t) - 1)
        if n < 1:
            return 0.0
        dt = self.history_t[-1] - self.history_t[-1 - n]
        return (self.history_area[-1] - self.history_area[-1 - n]) / dt if dt > 0 else 0.0

    def summary(self):
        """Key results as a dict with units in the keys."""
        return {
            "t [s]": self.t,
            "burned area [m^2]": self.burned_area,
            "burned area [ha]": self.burned_area / M2_PER_HECTARE,
            "burned area [acres]": self.burned_area / M2_PER_ACRE,
            "actively burning [m^2]": self.active_area,
            "max temperature [degC]": float(self.phi.max()),
            "max Courant [-]": self.coeffs.courant_max,
            "max cell Peclet [-]": self.coeffs.peclet_max,
        }
