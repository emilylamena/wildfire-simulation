"""Coupled wildfire model: ADI convection-diffusion + fuel-depletion feedback.

Governing equations (phi = temperature [degC], F = relative fuel load [-]):

    dphi/dt + v_eff . grad(phi) = div( kappa(x,y) grad(phi) ) + Q - lam (phi - T_amb)
    dF/dt   = -r(x,y)             where phi > T_ign and F > 0
    Q       = H r(x,y)            (heat released by the fuel being consumed)

Time stepping uses Strang operator splitting:

    reaction(dt/2)  ->  ADI convection-diffusion(dt)  ->  reaction(dt/2)

Effective transport fields:

    v_eff = c_w * U_wind * wind_mult(veg) * w_hat  +  c_s * tan^2(theta) * n_upslope
          = c_w * U_wind * wind_mult(veg) * w_hat  +  c_s * |grad z| * grad z
    kappa = kappa_0 * kappa_mult(veg) * (1 + b_s tan^2(theta))
    r     = r_0 * rate_mult(veg)

The slope term follows Rothermel's (1972) tan^2(theta) slope factor: the
upslope-pointing vector speeds the front going uphill (flames lean toward the
unburned fuel and preheat it) and slows it going downhill.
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
    # --- user-facing (main sliders)
    wind_speed: float = 6.0        # 10-m wind speed U_wind [m/s]
    wind_dir: float = 225.0        # direction wind blows FROM [deg clockwise from N]
    kappa: float = 5.0             # base effective thermal diffusivity kappa_0 [m^2/s]
    burn_rate: float = 0.005       # base fuel burn rate r_0 [1/s] (shrub burns out in ~140 s)
    # --- advanced physics
    T_ign: float = 300.0           # ignition temperature [degC]
    T_amb: float = 20.0            # ambient temperature [degC]
    heat_yield: float = 3000.0     # H: temperature rise per unit fuel burned [degC]
    cooling: float = 0.004         # lam: Newtonian cooling rate [1/s]
    wind_coupling: float = 0.04    # c_w: front advection per unit wind speed [-]
    slope_coeff: float = 0.6       # c_s: upslope advection at tan(theta)=1 [m/s]
    slope_kappa: float = 1.0       # b_s: slope preheating enhancement of kappa [-]
    scheme: str = "centered"       # 'centered' (Module 05) or 'upwind'
    # --- numerics
    dt: float = 1.0                # time step [s]
    T_ignite: float = 900.0        # temperature of an ignition kernel [degC]
    ignite_radius: float = 30.0    # ignition kernel radius [m]

    def copy(self, **kw):
        d = asdict(self)
        d.update(kw)
        return FireParams(**d)


class FireModel:
    def __init__(self, landscape=None, veg=None, params=None):
        self.params = params or FireParams()
        self.landscape = landscape or make_preset("Steep mountain ridge")
        if veg is None:
            veg, _ = make_vegetation("Mixed (terrain-derived)", self.landscape)
        self.veg = veg
        self._coeff_cache = None
        self.set_landscape(self.landscape, veg)

    # ------------------------------------------------------------------ setup
    def set_landscape(self, landscape, veg):
        self.landscape = landscape
        self.veg = np.asarray(veg, dtype=np.int16)
        L = landscape
        self.dx, self.dy = L.dx, L.dy
        self.x, self.y = L.x, L.y
        self.dzdx, self.dzdy = terrain_gradient(L.z, L.dx, L.dy)
        self.tan2 = np.minimum(self.dzdx ** 2 + self.dzdy ** 2, 1.5)   # cap ~50 deg
        self.F0, self.kmult, self.rmult, self.wmult = fuel_fields(self.veg)
        self.update_fields()
        self.reset()

    def set_vegetation(self, veg):
        self.set_landscape(self.landscape, veg)

    def update_params(self, **kw):
        for k, v in kw.items():
            setattr(self.params, k, v)
        self.update_fields()

    def update_fields(self):
        """Recompute kappa(x,y), r(x,y), v_eff(x,y) and the ADI coefficients."""
        p = self.params
        th = np.radians(p.wind_dir)
        # wind blows TOWARD (dir + 180): unit vector (east, north)
        wx, wy = -np.sin(th), -np.cos(th)
        uw = p.wind_coupling * p.wind_speed * self.wmult
        # upslope unit vector n = grad z / |grad z|;  slope advection = c_s tan^2(theta) n
        gmag = np.hypot(self.dzdx, self.dzdy)
        nx_up = np.where(gmag > 1e-9, self.dzdx / np.maximum(gmag, 1e-12), 0.0)
        ny_up = np.where(gmag > 1e-9, self.dzdy / np.maximum(gmag, 1e-12), 0.0)
        vs = p.slope_coeff * self.tan2
        self.vx = uw * wx + vs * nx_up
        self.vy = uw * wy + vs * ny_up
        self.K = p.kappa * self.kmult * (1.0 + p.slope_kappa * self.tan2)
        self.r = p.burn_rate * self.rmult
        self.coeffs = build_adi_coefficients(self.K, self.vx, self.vy,
                                             self.dx, self.dy, p.dt, p.scheme)

    def reset(self):
        p = self.params
        self.t = 0.0
        self.phi = np.full(self.landscape.shape, p.T_amb, dtype=float)
        self.F = self.F0.copy()
        self.Q = np.zeros_like(self.phi)
        self.history_t = [0.0]
        self.history_area = [0.0]
        self.history_active = [0.0]

    # ------------------------------------------------------------- ignition
    def ignite(self, x, y, radius=None):
        """Raise temperature to T_ignite inside a disc centred at (x, y) [m]."""
        r = self.params.ignite_radius if radius is None else radius
        r = max(r, 0.75 * max(self.dx, self.dy))
        X = self.x[None, :]
        Y = self.y[:, None]
        mask = (X - x) ** 2 + (Y - y) ** 2 <= r ** 2
        self.phi[mask] = np.maximum(self.phi[mask], self.params.T_ignite)
        return int(mask.sum())

    def ignite_preset(self, name):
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
            z[self.F0 <= 0] = np.inf
            z[:3, :] = z[-3:, :] = z[:, :3] = z[:, -3:] = np.inf
            iy, ix = np.unravel_index(np.argmin(z), z.shape)
            pts = [(self.x[ix], self.y[iy])]
        else:
            raise ValueError(name)
        return sum(self.ignite(px, py) for px, py in pts)

    # ---------------------------------------------------------- time stepping
    def step(self, nsteps=1):
        p = self.params
        T = p.T_amb
        for _ in range(nsteps):
            combustion_step(self.phi, self.F, self.r, p.heat_yield, p.T_ign,
                            p.T_amb, p.cooling, 0.5 * p.dt)
            adi_step(self.phi, self.coeffs, T, T, T, T)
            self.Q = combustion_step(self.phi, self.F, self.r, p.heat_yield, p.T_ign,
                                     p.T_amb, p.cooling, 0.5 * p.dt)
            self.t += p.dt
        self.history_t.append(self.t)
        self.history_area.append(self.burned_area)
        self.history_active.append(self.active_area)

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
