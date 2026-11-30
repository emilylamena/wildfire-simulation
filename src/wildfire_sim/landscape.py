"""Model inputs: terrain (elevation and slope) and vegetation (fuel) on the grid.

Arrays are stored as z[iy, ix], with row 0 on the southern edge (y = 0).

Sections:
    1. Landscape            holds the elevation grid
    2. terrain_gradient     slope by centered finite differences (used in the PDE)
    3. make_preset          made-up terrains (flat, ridge, canyon, hills, peak)
    4. vegetation classes   fuel load F0 and the K / r / wind multipliers of each class
    5. file input           reading uploaded grids and resampling them
"""
from dataclasses import dataclass, field

import numpy as np


# ---- 1. Landscape ----------------------------------------------------------
@dataclass
class Landscape:
    name: str                                      # label shown in the app
    z: np.ndarray                                  # elevation [m], shape (ny, nx)
    dx: float                                      # grid spacing in x [m]
    dy: float                                      # grid spacing in y [m]
    features: dict = field(default_factory=dict)   # extra masks, e.g. {"creek": bool array}
    landcover: np.ndarray = None                   # real vegetation classes (from geodata.py)
    source: str = ""                               # where the terrain came from

    @property
    def shape(self):
        return self.z.shape                        # (ny, nx)

    @property
    def x(self):
        return np.arange(self.z.shape[1]) * self.dx    # x of each column [m]

    @property
    def y(self):
        return np.arange(self.z.shape[0]) * self.dy    # y of each row [m]


# ---- 2. Terrain slope -------------------------------------------------------
def terrain_gradient(z, dx, dy):
    """Slope components dz/dx and dz/dy [m/m].

    Interior: centered differences, dz/dx[i] = (z[i+1] - z[i-1]) / (2 dx), second order.
    Edges: one-sided differences, first order. tan(theta) = |grad z|.
    """
    dzdx = np.empty_like(z, dtype=float)                             # space for dz/dx
    dzdy = np.empty_like(z, dtype=float)                             # space for dz/dy
    dzdx[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / (2 * dx)                # centered in x
    dzdy[1:-1, :] = (z[2:, :] - z[:-2, :]) / (2 * dy)                # centered in y
    dzdx[:, 0] = (z[:, 1] - z[:, 0]) / dx                            # west edge, forward
    dzdx[:, -1] = (z[:, -1] - z[:, -2]) / dx                         # east edge, backward
    dzdy[0, :] = (z[1, :] - z[0, :]) / dy                            # south edge, forward
    dzdy[-1, :] = (z[-1, :] - z[-2, :]) / dy                         # north edge, backward
    return dzdx, dzdy


def slope_degrees(dzdx, dzdy):
    """Slope angle theta [deg]."""
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))               # theta = atan |grad z|


def hillshade(z, dx, dy, exaggeration=1.0):
    """Shaded relief between 0 and 1, lit from the north-west. Only used for pictures."""
    dzdx, dzdy = terrain_gradient(z * exaggeration, dx, dy)          # surface slope
    az, alt = np.radians(315.0), np.radians(45.0)                    # sun direction and height
    lx = np.cos(alt) * np.sin(az)                                    # sun vector, east part
    ly = np.cos(alt) * np.cos(az)                                    # sun vector, north part
    lz = np.sin(alt)                                                 # sun vector, up part
    shade = (-dzdx * lx - dzdy * ly + lz) / np.sqrt(dzdx**2 + dzdy**2 + 1)  # cos(angle to the sun)
    return np.clip(shade, 0.0, 1.0)                                  # faces away from the sun = 0


# ---- 3. Made-up terrains ----------------------------------------------------
PRESETS = ["Flat plain", "Steep mountain ridge", "Canyon", "Rolling hills", "Isolated peak"]


def smooth_noise(shape, corr_cells, seed=0):
    """Smooth random field with mean 0 and standard deviation 1 (filtered white noise)."""
    rng = np.random.default_rng(seed)                                # same field every time
    ny, nx = shape
    kx = np.fft.fftfreq(nx)[None, :]                                 # wavenumbers in x
    ky = np.fft.fftfreq(ny)[:, None]                                 # wavenumbers in y
    filt = np.exp(-2 * (np.pi * corr_cells)**2 * (kx**2 + ky**2))    # Gaussian low-pass filter
    noise = rng.standard_normal(shape)                               # white noise
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))             # keep the long wavelengths
    f -= f.mean()                                                    # mean 0
    return f / f.std() if f.std() > 0 else f                         # std 1


def make_preset(name, width_m=1500.0, n=128, base_elev=1600.0):
    """A made-up terrain on an n x n grid covering width_m x width_m metres."""
    dx = width_m / (n - 1)                                           # grid spacing [m]
    x = np.arange(n) * dx                                            # node coordinates [m]
    X, Y = np.meshgrid(x, x)                                         # 2-D coordinate arrays
    W = width_m
    features = {}
    if name == "Flat plain":
        z = np.full((n, n), base_elev)                               # no slope at all
        desc = "Flat ground, so only wind and fuel matter."
    elif name == "Steep mountain ridge":
        xc = 0.62 * W + 0.04 * W * np.sin(2 * np.pi * Y / W)         # crest line, slightly wavy
        z = base_elev + 250.0 * np.exp(-((X - xc) / (0.2 * W))**2) + 0.02 * X
        desc = "North-south ridge with slopes up to about 35 deg. Light it on the west side."
    elif name == "Canyon":
        yc = 0.5 * W + 0.06 * W * np.sin(2 * np.pi * X / W)         # canyon floor, slightly wavy
        z = base_elev + 260.0 * (1 - np.exp(-((Y - yc) / (0.2 * W))**2)) + 0.04 * X
        features["creek"] = np.abs(Y - yc) < 1.2 * dx                # creek along the floor
        desc = "East-west canyon with a creek on the floor that can't burn."
    elif name == "Rolling hills":
        z = base_elev + 45.0 * smooth_noise((n, n), corr_cells=n / 10, seed=7)
        desc = "Random rolling hills, about +/-100 m."
    elif name == "Isolated peak":
        z = base_elev + 300.0 * np.exp(-((X - 0.55 * W)**2 + (Y - 0.55 * W)**2) / (0.22 * W)**2)
        desc = "A single peak. The fire wraps around it and runs up the sides."
    else:
        raise ValueError(f"Unknown terrain: {name}")
    return Landscape(name=name, z=z, dx=dx, dy=dx, features=features, source=f"Synthetic: {desc}")


# ---- 4. Vegetation (fuel) classes --------------------------------------------
@dataclass(frozen=True)
class VegClass:
    code: int          # number used in class grids
    name: str          # label
    color: str         # map colour
    F0: float          # starting fuel [-] (0 = can't burn)
    kappa_mult: float  # multiplies K
    rate_mult: float   # multiplies the burn rate r
    wind_mult: float   # multiplies the wind push (trees shelter the ground)


VEG_CLASSES = [
    #        code  name                        colour     F0    K x  r x  wind x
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
N_CLASSES = len(VEG_CLASSES)                       # 10 classes, codes 0-9
VEG_COLORS = [c.color for c in VEG_CLASSES]        # colours in code order, for the map

VEG_PRESETS = ["Mixed (terrain-derived)", "Mixed + 100 m firebreak", "Uniform grass",
               "Uniform shrub / brush", "Uniform timber", "Fuel strips: grass / shrub / timber",
               "Land cover (real, from location)", "Uploaded class grid"]


def fuel_fields(veg):
    """Turn a grid of class codes into four grids: F0, K multiplier, r multiplier, wind multiplier."""
    v = np.clip(np.asarray(veg, dtype=int), 0, N_CLASSES - 1)       # keep codes in range
    table = np.array([[c.F0, c.kappa_mult, c.rate_mult, c.wind_mult] for c in VEG_CLASSES])
    return tuple(table[v, k] for k in range(4))                     # look up each column


def terrain_derived(landscape, seed=3):
    """Patchy mixed fuel: timber on north-facing slopes, grass on south-facing ones,
    rock on cliffs steeper than 38 deg, water along creeks."""
    z = landscape.z
    noise = smooth_noise(z.shape, corr_cells=max(z.shape) / 14, seed=seed)  # random patches
    dzdx, dzdy = terrain_gradient(z, landscape.dx, landscape.dy)    # slope
    slope = slope_degrees(dzdx, dzdy)                               # slope angle [deg]
    g = np.hypot(dzdx, dzdy)
    north_facing = np.divide(-dzdy, g, out=np.zeros_like(g), where=g > 1e-3)  # +1 = faces north
    score = noise + 0.6 * north_facing * np.clip(slope / 20.0, 0, 1)   # high = wetter, more trees
    veg = np.full(z.shape, 4, dtype=np.int16)                       # shrub by default
    veg[score > 0.55] = 5                                           # timber
    veg[score < -0.6] = 3                                           # grass
    relief = z.max() - z.min()
    if relief > 800:                                                # only in real mountains:
        veg[z > z.min() + 0.92 * relief] = 0                        # bare rock on the summits
    veg[slope > 38] = 0                                             # cliffs
    if "creek" in landscape.features:
        veg[landscape.features["creek"]] = 1                        # water
    return veg


def add_firebreak(veg, landscape, width_m=100.0):
    """Clear a straight east-west strip (no fuel) across the northern part of the map.
    With the default parameters 100 m holds in light wind but not in strong wind."""
    out = veg.copy()
    strip = np.abs(landscape.y - 0.7 * landscape.y[-1]) <= width_m / 2   # rows inside the strip
    out[strip, :] = 2                                                # road / firebreak class
    return out


def make_vegetation(preset, landscape, uploaded=None):
    """Vegetation class grid for one of VEG_PRESETS. Returns (veg, note for the user)."""
    uniform = {"Uniform grass": 3, "Uniform shrub / brush": 4, "Uniform timber": 5}
    if preset in uniform:
        return np.full(landscape.shape, uniform[preset], np.int16), ""
    if preset == "Mixed + 100 m firebreak":
        return add_firebreak(terrain_derived(landscape), landscape), ""
    if preset == "Fuel strips: grass / shrub / timber":
        veg = np.full(landscape.shape, 4, np.int16)                 # shrub in the middle third
        y = landscape.y
        veg[y > 2 * y[-1] / 3, :] = 3                               # grass in the north third
        veg[y < y[-1] / 3, :] = 5                                   # timber in the south third
        return veg, ""
    if preset == "Land cover (real, from location)":
        if landscape.landcover is not None and landscape.landcover.shape == landscape.shape:
            return landscape.landcover.astype(np.int16), ""
        return terrain_derived(landscape), ("No real land cover loaded (pick 'Location' as the "
                                            "terrain source), so the terrain-derived mix is used.")
    if preset == "Uploaded class grid":
        if uploaded is not None:
            return uploaded, ""
        return terrain_derived(landscape), "No class grid uploaded, so the terrain-derived mix is used."
    return terrain_derived(landscape), ""                           # "Mixed (terrain-derived)"


# ---- 5. File input and resampling --------------------------------------------
def bilinear_sample(src, fx, fy):
    """Values of src[iy, ix] at fractional indices (fx, fy), by bilinear interpolation."""
    ny, nx = src.shape
    fx, fy = np.clip(fx, 0, nx - 1), np.clip(fy, 0, ny - 1)         # stay inside the grid
    x0 = np.minimum(fx.astype(int), nx - 2)                         # lower-left corner, column
    y0 = np.minimum(fy.astype(int), ny - 2)                         # lower-left corner, row
    tx, ty = fx - x0, fy - y0                                       # position inside the cell
    return ((1 - tx) * (1 - ty) * src[y0, x0] + tx * (1 - ty) * src[y0, x0 + 1]
            + (1 - tx) * ty * src[y0 + 1, x0] + tx * ty * src[y0 + 1, x0 + 1])


def resample_to_grid(z_src, dx_src, dy_src, n_max):
    """Resample a DEM so its longer side has n_max cells. Returns (z, dx, dy)."""
    ny_s, nx_s = z_src.shape
    W, H = (nx_s - 1) * dx_src, (ny_s - 1) * dy_src                 # size of the area [m]
    nx = n_max if W >= H else max(16, round(n_max * W / H))         # keep the aspect ratio
    ny = n_max if H > W else max(16, round(n_max * H / W))
    fx = np.linspace(0, nx_s - 1, nx)[None, :] * np.ones((ny, 1))   # where to sample, columns
    fy = np.linspace(0, ny_s - 1, ny)[:, None] * np.ones((1, nx))   # where to sample, rows
    return bilinear_sample(z_src, fx, fy), W / (nx - 1), H / (ny - 1)


def regrid_landscape(L, n_max):
    """Put a Landscape on a new grid size (elevation bilinear, masks nearest neighbour)."""
    z, dx, dy = resample_to_grid(L.z, L.dx, L.dy, n_max)            # new elevation grid
    iy = np.round(np.linspace(0, L.z.shape[0] - 1, z.shape[0])).astype(int)  # nearest old rows
    ix = np.round(np.linspace(0, L.z.shape[1] - 1, z.shape[1])).astype(int)  # nearest old columns
    feats = {k: m[np.ix_(iy, ix)] for k, m in L.features.items()}   # resample the masks
    lc = L.landcover[np.ix_(iy, ix)] if L.landcover is not None else None
    return Landscape(L.name, z, dx, dy, feats, lc, L.source)


def parse_dem_text(text, default_cellsize=10.0, n_max=128, name="Uploaded DEM"):
    """Read an elevation file and resample it onto the simulation grid.

    Accepts ESRI ASCII (.asc, the header gives the cell size) or a plain text/CSV
    matrix of elevations in metres (cell size = default_cellsize). The first row is north.
    """
    header, rows = {}, []
    keys = {"ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
            "cellsize", "nodata_value", "dx", "dy"}                 # ESRI header words
    for line in text.splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()   # commas, semicolons or spaces
        if not parts or parts[0].startswith("#"):
            continue                                                # blank line or comment
        if parts[0].lower() in keys and not rows:
            header[parts[0].lower()] = float(parts[1])              # header line
            continue
        try:
            rows.append([float(p) for p in parts])                  # a row of elevations
        except ValueError:
            if rows:                                                # text after the data started
                raise ValueError(f"Could not read this line of the DEM: {line[:60]!r}")
    if not rows:
        raise ValueError("No elevation numbers found in the file.")
    if len({len(r) for r in rows}) > 1:                             # rows wrapped over several lines
        if "ncols" not in header or "nrows" not in header:
            raise ValueError("The rows have different lengths.")
        nr, nc = int(header["nrows"]), int(header["ncols"])
        z = np.array([v for r in rows for v in r])[: nr * nc].reshape(nr, nc)
    else:
        z = np.array(rows, dtype=float)
    if min(z.shape) < 3:
        raise ValueError("The DEM must be at least 3 x 3 cells.")
    bad = ~np.isfinite(z)                                           # NaN or inf
    if "nodata_value" in header:
        bad |= np.isclose(z, header["nodata_value"])                # the file's missing value
    if bad.all():
        raise ValueError("The DEM only contains missing values.")
    z[bad] = z[~bad].mean()                                         # fill holes with the mean

    dx = header.get("dx", header.get("cellsize", default_cellsize))  # cell size [m]
    dy = header.get("dy", header.get("cellsize", default_cellsize))
    yll = header.get("yllcorner", header.get("yllcenter"))
    note = ""
    if dx < 0.05 and yll is not None and abs(yll) <= 90:            # cell size is in degrees
        lat = yll + 0.5 * z.shape[0] * dy                           # latitude of the centre
        dx, dy = dx * 111_320.0 * np.cos(np.radians(lat)), dy * 110_540.0   # degrees -> metres
        note = f" (cell size converted from degrees at latitude {lat:.2f})"
    zs, gdx, gdy = resample_to_grid(z[::-1, :], dx, dy, n_max)      # flip so row 0 is south
    src = (f"{name}: {z.shape[1]} x {z.shape[0]} cells at {dx:.1f} x {dy:.1f} m{note}, "
           f"resampled to {zs.shape[1]} x {zs.shape[0]} cells at {gdx:.1f} x {gdy:.1f} m")
    return Landscape(name, zs, gdx, gdy, source=src)


def parse_veg_text(text, shape):
    """Read a grid of class codes 0-9 (first row = north) and resample it to `shape`."""
    rows = []
    for line in text.splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()
        if not parts or parts[0].startswith("#"):
            continue                                                # blank line or comment
        try:
            rows.append([int(float(p)) for p in parts])             # a row of codes
        except ValueError:
            continue                                                # skip header text
    if not rows:
        raise ValueError("No class codes found.")
    width = min(map(len, rows))                                     # trim ragged rows
    g = np.array([r[:width] for r in rows], dtype=np.int16)[::-1, :]   # flip so row 0 is south
    if g.min() < 0 or g.max() >= N_CLASSES:
        raise ValueError(f"Class codes must be between 0 and {N_CLASSES - 1}.")
    iy = np.round(np.linspace(0, g.shape[0] - 1, shape[0])).astype(int)   # nearest rows
    ix = np.round(np.linspace(0, g.shape[1] - 1, shape[1])).astype(int)   # nearest columns
    return g[np.ix_(iy, ix)]


def sample_dem_text(n=80, cellsize=20.0, seed=11):
    """A made-up ESRI ASCII DEM, offered as a download for trying the upload button."""
    x = np.arange(n) * cellsize                                     # node coordinates [m]
    X, Y = np.meshgrid(x, x)
    W = x[-1]
    z = (2100 + 260 * np.exp(-((X - 0.7 * W) / (0.18 * W))**2)      # a north-south ridge
         + 140 * np.exp(-((Y - 0.25 * W) / (0.15 * W))**2)          # an east-west ridge
         + 25 * smooth_noise((n, n), n / 12, seed))[::-1, :]        # bumps; flip so row 0 = north
    head = f"ncols {n}\nnrows {n}\nxllcorner 0\nyllcorner 0\ncellsize {cellsize}\nNODATA_value -9999\n"
    return head + "\n".join(" ".join(f"{v:.1f}" for v in row) for row in z) + "\n"
