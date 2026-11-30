r"""The wildfire model, built on top of the convection-diffusion solver.

Each grid cell stores two numbers:
    phi  temperature [degC]
    F    fuel left [-]  (1 = dense timber, 0.35 = grass, 0 = nothing left to burn)

The temperature equation is convection-diffusion plus two extra terms:

    dphi/dt + v . grad(phi) = div(K grad(phi))  +  Q  -  lam (phi - T_amb)
                              \_______________/    |     \______________/
                               solver.py (ADI)     |      cooling to the air
                                                   heat from burning fuel, Q = H r

The two extra terms only involve the cell itself, so combustion_step() solves them
cell by cell, separately from ADI:
    - a cell burns when phi > T_ign and it still has fuel (F > 0)
    - while it burns, dF/dt = -r and it releases heat Q = H r
    - once F = 0 it is charred: it can only cool

That gives the feedback that moves the fire: a burning cell heats its neighbours
(through ADI), a neighbour passes T_ign, it starts burning, and so on.

Initial conditions:  phi = T_amb everywhere (plus ignition discs), F = F0 from the vegetation
Boundary conditions: phi = T_amb on all four edges
One time step:       burn dt/2 -> ADI dt -> burn dt/2   (Strang splitting)
"""
from dataclasses import dataclass

import numpy as np

from .landscape import fuel_fields, terrain_gradient
from .solver import adi_step, build_adi_coefficients

M2_PER_HECTARE = 1.0e4                     # square metres in a hectare
M2_PER_ACRE = 4046.8564224                 # square metres in an acre


@dataclass
class FireParams:
    """Model parameters. The defaults give spread rates of about 0.25-0.75 m/s."""
    wind_speed: float = 6.0        # wind speed U [m/s]
    wind_dir: float = 225.0        # direction the wind blows FROM [deg clockwise from north]
    kappa: float = 5.0             # base diffusivity kappa_0 [m^2/s]
    burn_rate: float = 0.005       # base burn rate r_0 [1/s]
    T_ign: float = 300.0           # ignition temperature [degC]
    T_amb: float = 20.0            # air temperature, also the initial and boundary value [degC]
    heat_yield: float = 3000.0     # H, temperature rise per unit of fuel burned [degC]
    cooling: float = 0.004         # lam, cooling rate [1/s]
    wind_coupling: float = 0.04    # c_w, fraction of the wind speed that pushes heat [-]
    slope_coeff: float = 0.6       # c_s, uphill push at tan(theta) = 1 [m/s]
    slope_kappa: float = 1.0       # b_s, extra diffusivity on slopes [-]
    scheme: str = "centered"       # convection difference: "centered" (Module 05) or "upwind"
    dt: float = 1.0                # time step [s]
    T_ignite: float = 900.0        # temperature of an ignition disc [degC]
    ignite_radius: float = 30.0    # radius of an ignition disc [m]


def combustion_step(phi, F, r, H, T_ign, T_amb, lam, dt):
    """Burn fuel, release heat and cool every cell for a time dt (phi and F change in place).

    No neighbours are involved, so this is just an ODE in each cell, done in four steps.
    """
    r = np.broadcast_to(np.asarray(r, dtype=float), phi.shape)       # burn rate in every cell

    # step 1: which cells burn? hot enough AND fuel left
    burning = (phi > T_ign) & (F > 0) & (r > 0)

    # step 2: fuel used this step is r*dt, but never more than what is left
    dF = np.where(burning, np.minimum(F, r * dt), 0.0)
    F -= dF                                                          # use it up
    np.maximum(F, 0.0, out=F)                                        # no negative fuel from round-off

    # step 3: cooling. dphi/dt = -lam (phi - T_amb) has the solution
    # (phi - T_amb) exp(-lam t), so the gap to T_amb shrinks by exp(-lam dt)
    cooled = T_amb + (phi - T_amb) * np.exp(-lam * dt)

    # step 4: heat from the fuel that burned. Roughly H*dF, but the fuel only burns
    # for the first tau = dF/r seconds and that heat also cools a little before the
    # step ends. Writing it this way makes the update exact (verification notebook,
    # section 5). As lam -> 0 it becomes H*dF.
    if lam > 0:
        tau = np.where(burning, dF / np.where(r > 0, r, 1.0), 0.0)   # burning time this step
        heat = (H * r / lam) * (1 - np.exp(-lam * tau)) * np.exp(-lam * (dt - tau))
    else:
        heat = H * dF                                                # no cooling: all of it stays
    phi[:] = cooled + heat                                           # new temperature


class FireModel:
    """A fire on a Landscape (see landscape.py).

        L = make_preset("Steep mountain ridge")
        veg, _ = make_vegetation("Mixed (terrain-derived)", L)
        m = FireModel(L, veg, FireParams(wind_speed=8))
        m.ignite_preset("Center point")
        m.run(600)                      # 600 s of simulated time
        print(m.burned_area)            # [m^2]
    """

    def __init__(self, landscape, veg, params=None):
        self.params = params or FireParams()                         # default parameters if none given
        self.set_landscape(landscape, veg)                           # build everything else

    def set_landscape(self, landscape, veg):
        """Set terrain and vegetation, work out slope and fuel properties, then reset."""
        self.landscape = landscape                                   # elevation grid
        self.veg = np.asarray(veg, dtype=np.int16)                   # vegetation class per cell
        self.dx, self.dy = landscape.dx, landscape.dy                # grid spacing [m]
        self.x, self.y = landscape.x, landscape.y                    # node coordinates [m]
        self.dzdx, self.dzdy = terrain_gradient(landscape.z, self.dx, self.dy)  # slope (centered differences)
        self.tan2 = np.minimum(self.dzdx**2 + self.dzdy**2, 1.5)     # tan^2(theta), capped near 51 deg
        self.F0, self.kmult, self.rmult, self.wmult = fuel_fields(self.veg)  # per-cell fuel numbers
        self.update_fields()                                         # K, v, r and the ADI matrices
        self.reset()                                                 # initial conditions

    def update_params(self, **kw):
        """Change parameters mid-run (from a slider) without restarting the fire."""
        for k, v in kw.items():                                      # e.g. wind_speed=10
            setattr(self.params, k, v)                               # store the new value
        self.update_fields()                                         # rebuild K, v, r

    def update_fields(self):
        """Build v(x,y), K(x,y) and r(x,y) for every cell, then the ADI coefficients."""
        p = self.params

        # 1. wind part of v, the same direction everywhere.
        # wind_dir is where the wind comes FROM, so it blows toward (-sin, -cos).
        # Example: from the west (270) gives (-sin 270, -cos 270) = (1, 0), i.e. east.
        th = np.radians(p.wind_dir)                                  # degrees -> radians
        wind_x, wind_y = -np.sin(th), -np.cos(th)                    # unit vector it blows toward
        wind_speed = p.wind_coupling * p.wind_speed * self.wmult     # push [m/s], less under trees

        # 2. slope part of v, pointing uphill and stronger on steep ground.
        g = np.hypot(self.dzdx, self.dzdy)                           # |grad z| = tan(theta)
        uphill_x = np.divide(self.dzdx, g, out=np.zeros_like(g), where=g > 1e-9)  # unit vector uphill,
        uphill_y = np.divide(self.dzdy, g, out=np.zeros_like(g), where=g > 1e-9)  # zero on flat cells
        slope_speed = p.slope_coeff * self.tan2                      # c_s tan^2(theta) [m/s]

        # 3. total velocity
        self.vx = wind_speed * wind_x + slope_speed * uphill_x       # east component [m/s]
        self.vy = wind_speed * wind_y + slope_speed * uphill_y       # north component [m/s]

        # 4. diffusivity and burn rate: base value times the fuel multiplier
        self.K = p.kappa * self.kmult * (1 + p.slope_kappa * self.tan2)  # K grows on slopes [m^2/s]
        self.r = p.burn_rate * self.rmult                            # [1/s]

        # 5. the ADI coefficients only depend on K, v, dx and dt, so build them once here
        self.coeffs = build_adi_coefficients(self.K, self.vx, self.vy,
                                             self.dx, self.dy, p.dt, p.scheme)

    def reset(self):
        """Initial conditions: air temperature everywhere, full fuel, t = 0."""
        self.t = 0.0                                                 # simulated time [s]
        self.phi = np.full(self.landscape.shape, float(self.params.T_amb))  # temperature [degC]
        self.F = self.F0.copy()                                      # fuel starts full
        self.history_t = [0.0]                                       # times for the area plot
        self.history_area = [0.0]                                    # burned area at those times
        self.history_active = [0.0]                                  # burning area at those times

    def ignite(self, x, y, radius=None):
        """Heat a disc centred on (x, y) [m] to T_ignite. Returns how many cells it covers."""
        r = radius or self.params.ignite_radius                      # disc radius [m]
        r = max(r, 0.75 * max(self.dx, self.dy))                     # at least about one cell
        disc = (self.x[None, :] - x)**2 + (self.y[:, None] - y)**2 <= r**2  # cells inside the disc
        self.phi[disc] = np.maximum(self.phi[disc], self.params.T_ignite)   # never cool a cell down
        return int(disc.sum())                                       # number of cells lit

    def ignite_preset(self, name):
        """Named ignition patterns used by the app, the example and the notebooks."""
        W, H = self.x[-1], self.y[-1]                                # domain width and height [m]
        if name == "Center point":
            pts = [(0.5 * W, 0.5 * H)]                               # middle of the map
        elif name == "Upwind edge point":
            th = np.radians(self.params.wind_dir)                    # the side the wind comes from
            pts = [(0.5 * W + 0.38 * W * np.sin(th), 0.5 * H + 0.38 * H * np.cos(th))]
        elif name == "West line (N-S)":
            pts = [(0.15 * W, yy) for yy in np.linspace(0.3 * H, 0.7 * H, 9)]    # short line
        elif name == "West edge line (full height)":
            pts = [(0.1 * W, yy) for yy in np.linspace(0.04 * H, 0.96 * H, 40)]  # nearly full height
        elif name == "Three spot fires":
            pts = [(0.3 * W, 0.3 * H), (0.55 * W, 0.45 * H), (0.35 * W, 0.65 * H)]
        elif name == "Lowest valley point":
            z = np.where(self.F0 > 0, self.landscape.z, np.inf)      # only cells that can burn
            z[:3, :] = z[-3:, :] = z[:, :3] = z[:, -3:] = np.inf     # keep away from the edges
            iy, ix = np.unravel_index(np.argmin(z), z.shape)         # lowest remaining cell
            pts = [(self.x[ix], self.y[iy])]
        else:
            raise ValueError(f"Unknown ignition pattern: {name}")
        return sum(self.ignite(px, py) for px, py in pts)            # total cells lit

    def step(self, nsteps=1):
        """Take nsteps time steps of length dt, then record the burned area.

        Burning/cooling only involves each cell, while convection-diffusion involves
        neighbours, so they are solved one after the other. Half a step of burning,
        a full ADI step, then another half step of burning (Strang splitting) keeps
        the whole step second order in dt.
        """
        p = self.params
        burn = (self.r, p.heat_yield, p.T_ign, p.T_amb, p.cooling)  # combustion arguments
        Tb = p.T_amb                                                 # boundary value on every edge
        for _ in range(nsteps):
            combustion_step(self.phi, self.F, *burn, p.dt / 2)       # 1. burn for dt/2
            adi_step(self.phi, self.coeffs, Tb, Tb, Tb, Tb)          # 2. convection-diffusion for dt
            combustion_step(self.phi, self.F, *burn, p.dt / 2)       # 3. burn for dt/2
            self.t += p.dt                                           # advance the clock
        self.history_t.append(self.t)                                # save a point for the plot
        self.history_area.append(self.burned_area)
        self.history_active.append(self.active_area)

    def run(self, t_end, record_every=10):
        """Keep stepping until the simulated time reaches t_end [s]."""
        while self.t < t_end - 1e-9:                                 # small tolerance for round-off
            left = round((t_end - self.t) / self.params.dt)          # steps still needed
            self.step(max(1, min(record_every, left)))               # record area every few steps
        return self                                                  # lets you write m.run(600).burned_area

    # ---- results ----------------------------------------------------------
    @property
    def burned_mask(self):
        """Charred cells: they had fuel and it is all gone."""
        return (self.F0 > 0) & (self.F <= 0)

    @property
    def burning_mask(self):
        """Cells burning right now."""
        return (self.phi > self.params.T_ign) & (self.F > 0)

    @property
    def burned_area(self):
        """Charred area [m^2]."""
        return float(self.burned_mask.sum() * self.dx * self.dy)

    @property
    def active_area(self):
        """Area burning right now [m^2]."""
        return float(self.burning_mask.sum() * self.dx * self.dy)

    def spread_rate(self, window=5):
        """How fast the burned area has grown over the last few records [m^2/s]."""
        n = min(window, len(self.history_t) - 1)                     # how far back to look
        if n < 1:
            return 0.0                                               # nothing recorded yet
        dt = self.history_t[-1] - self.history_t[-1 - n]             # time between the records
        dA = self.history_area[-1] - self.history_area[-1 - n]       # area gained
        return dA / dt if dt > 0 else 0.0

    def summary(self):
        """The main results in a dict (units are in the keys)."""
        return {
            "t [s]": self.t,
            "burned area [m^2]": self.burned_area,
            "burned area [ha]": self.burned_area / M2_PER_HECTARE,
            "burned area [acres]": self.burned_area / M2_PER_ACRE,
            "actively burning [m^2]": self.active_area,
            "max temperature [degC]": float(self.phi.max()),
            "max Courant [-]": self.coeffs["courant_max"],
            "max cell Peclet [-]": self.coeffs["peclet_max"],
        }
