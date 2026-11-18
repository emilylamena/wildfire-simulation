"""Vegetation / fuel classes and spatially varying fuel maps.

Each class sets, cell by cell:
    F0          initial relative fuel load F(x, y, t=0) [-]   (0 = nothing to burn)
    kappa_mult  multiplier on the effective thermal diffusivity kappa [-]
    rate_mult   multiplier on the fuel burn rate r [-]
    wind_mult   wind-coupling multiplier (canopy sheltering) [-]

Fine fuels (grass) burn out quickly and carry heat fast; dense timber holds
much more fuel and burns longer but spreads more slowly under its canopy.
"""
from dataclasses import dataclass

import numpy as np

from .terrain import smooth_noise, terrain_gradient


@dataclass(frozen=True)
class VegClass:
    code: int
    name: str
    color: str
    F0: float
    kappa_mult: float
    rate_mult: float
    wind_mult: float


VEG_CLASSES = [
    VegClass(0, "Barren rock / bare ground", "#a39e93", 0.00, 1.0, 0.0, 1.0),
    VegClass(1, "Water",                     "#4a90c2", 0.00, 1.0, 0.0, 1.0),
    VegClass(2, "Road / firebreak",          "#3b3b3b", 0.00, 1.0, 0.0, 1.0),
    VegClass(3, "Grass / rangeland",         "#d8c96a", 0.35, 1.6, 2.5, 1.3),
    VegClass(4, "Shrub / brush",             "#9cae5a", 0.70, 1.0, 1.0, 1.0),
    VegClass(5, "Timber (dense forest)",     "#2f6b3a", 1.00, 0.7, 0.8, 0.6),
    VegClass(6, "Cropland",                  "#e3a857", 0.45, 1.3, 2.0, 1.2),
    VegClass(7, "Wetland / flooded veg.",    "#6fb7a8", 0.20, 0.5, 0.5, 0.8),
    VegClass(8, "Built-up / urban",          "#c26d6d", 0.15, 0.7, 0.5, 0.8),
    VegClass(9, "Snow / ice",                "#eef3f7", 0.00, 1.0, 0.0, 1.0),
]
N_CLASSES = len(VEG_CLASSES)
VEG_COLORS = [c.color for c in VEG_CLASSES]

_F0 = np.array([c.F0 for c in VEG_CLASSES])
_KM = np.array([c.kappa_mult for c in VEG_CLASSES])
_RM = np.array([c.rate_mult for c in VEG_CLASSES])
_WM = np.array([c.wind_mult for c in VEG_CLASSES])

# Esri / Impact Observatory Sentinel-2 10 m land cover classes -> our classes
ESRI_LC_TO_VEG = {
    0: 4,   # no data          -> shrub (neutral default)
    1: 1,   # water
    2: 5,   # trees            -> timber
    4: 7,   # flooded vegetation -> wetland
    5: 6,   # crops
    7: 8,   # built area
    8: 0,   # bare ground
    9: 9,   # snow / ice
    10: 4,  # clouds           -> shrub (unknown)
    11: 3,  # rangeland        -> grass / rangeland
}


def esri_to_veg(lc):
    lut = np.full(256, 4, dtype=np.int16)
    for k, v in ESRI_LC_TO_VEG.items():
        lut[k] = v
    return lut[np.asarray(lc, dtype=np.uint8)]


def fuel_fields(veg):
    """Return (F0, kappa_mult, rate_mult, wind_mult) arrays for a class grid."""
    v = np.clip(np.asarray(veg, dtype=int), 0, N_CLASSES - 1)
    return _F0[v], _KM[v], _RM[v], _WM[v]


VEG_PRESETS = [
    "Mixed (terrain-derived)",
    "Mixed + 100 m firebreak",
    "Uniform grass",
    "Uniform shrub / brush",
    "Uniform timber",
    "Land cover (real, from location)",
    "Uploaded class grid",
]


def terrain_derived(landscape, seed=3):
    """Plausible mixed vegetation from terrain: patchy fuels, timber on
    north-facing slopes, grass on sun-exposed south slopes, bare rock on very
    steep slopes / high summits, water along mapped creeks."""
    z, dx, dy = landscape.z, landscape.dx, landscape.dy
    ny, nx = z.shape
    noise = smooth_noise((ny, nx), corr_cells=max(nx, ny) / 14, seed=seed)
    dzdx, dzdy = terrain_gradient(z, dx, dy)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # aspect: direction the slope FACES; northness = +1 for north-facing
    gmag = np.hypot(dzdx, dzdy)
    with np.errstate(invalid="ignore", divide="ignore"):
        northness = np.where(gmag > 1e-3, dzdy / np.maximum(gmag, 1e-12), 0.0)
    # dzdy > 0 means terrain rises to the north -> the slope faces south
    northness = -northness
    score = noise + 0.6 * northness * np.clip(slope / 20.0, 0, 1)

    veg = np.full((ny, nx), 4, dtype=np.int16)        # shrub
    veg[score > 0.55] = 5                             # timber
    veg[score < -0.6] = 3                             # grass
    zr = z.max() - z.min()
    if zr > 800:                                      # alpine relief only
        veg[z > z.min() + 0.92 * zr] = 0              # rocky summits
    veg[slope > 38] = 0                               # cliffs
    for key, code in (("creek", 1), ("road", 2)):
        if key in landscape.features:
            veg[landscape.features[key]] = code
    return veg


def add_road(veg, landscape, width_m=100.0):
    """Straight E-W cleared firebreak (no fuel, F0 = 0) across the northern third.
    In this model a break must be several diffusion lengths wide to hold: with the
    default parameters 100 m holds in light wind (<= ~6 m/s) but is breached by
    advected heat in strong wind (>= ~12 m/s); 20 m roads never hold."""
    ny, nx = veg.shape
    y = landscape.y
    yc = 0.7 * y[-1]
    rows = np.abs(y - yc) <= max(width_m / 2, 0.51 * landscape.dy)
    out = veg.copy()
    out[rows, :] = 2
    return out


def make_vegetation(preset, landscape, uploaded=None):
    """Return (veg_class_grid, note)."""
    shape = landscape.shape
    if preset == "Uniform grass":
        return np.full(shape, 3, np.int16), ""
    if preset == "Uniform shrub / brush":
        return np.full(shape, 4, np.int16), ""
    if preset == "Uniform timber":
        return np.full(shape, 5, np.int16), ""
    if preset == "Mixed + 100 m firebreak":
        return add_road(terrain_derived(landscape), landscape), ""
    if preset == "Land cover (real, from location)":
        if landscape.landcover is not None and landscape.landcover.shape == shape:
            return landscape.landcover.astype(np.int16), ""
        return terrain_derived(landscape), ("No real land cover loaded (choose 'Location on the "
                                            "globe' as the terrain source); using terrain-derived mix.")
    if preset == "Uploaded class grid":
        if uploaded is not None:
            return uploaded, ""
        return terrain_derived(landscape), "No class grid uploaded; using terrain-derived mix."
    return terrain_derived(landscape), ""


def parse_veg_text(text, shape):
    """Parse an integer class grid (codes 0-9, first row = north) and
    nearest-neighbour resample it to the simulation grid `shape`."""
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            rows.append([int(float(p)) for p in parts])
        except ValueError:
            continue
    if not rows:
        raise ValueError("No numeric class codes found.")
    n = min(len(r) for r in rows)
    g = np.array([r[:n] for r in rows], dtype=np.int16)[::-1, :]
    if g.min() < 0 or g.max() >= N_CLASSES:
        raise ValueError(f"Class codes must be 0-{N_CLASSES - 1}.")
    ny, nx = shape
    iy = np.round(np.linspace(0, g.shape[0] - 1, ny)).astype(int)
    ix = np.round(np.linspace(0, g.shape[1] - 1, nx)).astype(int)
    return g[np.ix_(iy, ix)]
