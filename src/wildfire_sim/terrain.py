"""Terrain: synthetic landscapes, DEM file parsing/resampling, slope and hillshade.

All elevation arrays are z[iy, ix] in metres, with row 0 at the southern
(y = 0) edge of the domain.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Landscape:
    """Elevation model on the simulation grid."""
    name: str
    z: np.ndarray                 # elevation [m], shape (ny, nx)
    dx: float                     # grid spacing in x [m]
    dy: float                     # grid spacing in y [m]
    features: dict = field(default_factory=dict)   # optional boolean masks, e.g. 'creek', 'road'
    landcover: np.ndarray = None  # optional vegetation class grid from a real data source
    source: str = ""              # human-readable provenance / attribution

    @property
    def shape(self):
        return self.z.shape

    @property
    def x(self):
        return np.arange(self.z.shape[1]) * self.dx

    @property
    def y(self):
        return np.arange(self.z.shape[0]) * self.dy


# --------------------------------------------------------------------------
# Spatial derivatives
# --------------------------------------------------------------------------
def terrain_gradient(z, dx, dy):
    '''Centered finite-difference terrain gradient.
        dz/dx[i] = (z[i+1] - z[i-1]) / (2 dx)   (interior, 2nd-order)
        one-sided first-order differences on the domain edges.
    input:
        z : elevation [m], array (ny, nx);  dx, dy : grid spacing [m]
    output:
        dzdx, dzdy : slope components [m/m]
    '''
    dzdx = np.empty_like(z, dtype=float)
    dzdy = np.empty_like(z, dtype=float)

    ## . . Centered differences in the interior
    dzdx[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / (2 * dx)
    dzdy[1:-1, :] = (z[2:, :] - z[:-2, :]) / (2 * dy)

    ## . . One-sided differences on the edges
    dzdx[:, 0] = (z[:, 1] - z[:, 0]) / dx
    dzdx[:, -1] = (z[:, -1] - z[:, -2]) / dx
    dzdy[0, :] = (z[1, :] - z[0, :]) / dy
    dzdy[-1, :] = (z[-1, :] - z[-2, :]) / dy
    return dzdx, dzdy


def slope_degrees(dzdx, dzdy):
    """Terrain slope angle theta [deg], tan(theta) = |grad z|."""
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def hillshade(z, dx, dy, azimuth_deg=315.0, altitude_deg=45.0, exaggeration=1.0):
    """Lambertian shaded relief in [0, 1] (sun from the NW by default)."""
    dzdx, dzdy = terrain_gradient(z * exaggeration, dx, dy)
    az, alt = np.radians(azimuth_deg), np.radians(altitude_deg)
    # surface normal (-dz/dx, -dz/dy, 1), light vector with x = east, y = north
    lx, ly, lz = np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)
    norm = np.sqrt(dzdx ** 2 + dzdy ** 2 + 1.0)
    shade = (-dzdx * lx - dzdy * ly + lz) / norm
    return np.clip(shade, 0.0, 1.0)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def smooth_noise(shape, corr_cells, seed=0):
    """Gaussian-correlated random field (zero mean, unit std) via FFT filtering."""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    w = rng.standard_normal(shape)
    kx = np.fft.fftfreq(nx)[None, :]
    ky = np.fft.fftfreq(ny)[:, None]
    filt = np.exp(-2 * (np.pi * corr_cells) ** 2 * (kx ** 2 + ky ** 2))
    f = np.real(np.fft.ifft2(np.fft.fft2(w) * filt))
    f -= f.mean()
    s = f.std()
    return f / s if s > 0 else f


def bilinear_sample(src, fx, fy):
    """Sample src[iy, ix] at fractional indices (fx, fy) (arrays of equal shape)."""
    ny, nx = src.shape
    fx = np.clip(fx, 0, nx - 1)
    fy = np.clip(fy, 0, ny - 1)
    x0 = np.minimum(np.floor(fx).astype(int), nx - 2) if nx > 1 else np.zeros_like(fx, int)
    y0 = np.minimum(np.floor(fy).astype(int), ny - 2) if ny > 1 else np.zeros_like(fy, int)
    tx = fx - x0
    ty = fy - y0
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    return ((1 - tx) * (1 - ty) * src[y0, x0] + tx * (1 - ty) * src[y0, x1]
            + (1 - tx) * ty * src[y1, x0] + tx * ty * src[y1, x1])


def grid_shape_for(width_m, height_m, n_max):
    """(ny, nx) with the longer side = n_max cells and ~square cells."""
    if width_m >= height_m:
        nx = n_max
        ny = max(16, int(round(n_max * height_m / width_m)))
    else:
        ny = n_max
        nx = max(16, int(round(n_max * width_m / height_m)))
    return ny, nx


def resample_to_grid(z_src, dx_src, dy_src, n_max):
    """Bilinear resampling of a DEM onto a simulation grid covering the same extent."""
    ny_s, nx_s = z_src.shape
    W = (nx_s - 1) * dx_src
    H = (ny_s - 1) * dy_src
    ny, nx = grid_shape_for(W, H, n_max)
    fx = np.linspace(0, nx_s - 1, nx)[None, :] * np.ones((ny, 1))
    fy = np.linspace(0, ny_s - 1, ny)[:, None] * np.ones((1, nx))
    z = bilinear_sample(z_src, fx, fy)
    return z, W / (nx - 1), H / (ny - 1)


def regrid_landscape(L, n_max):
    """Resample an existing Landscape (DEM bilinear, masks/land cover nearest)."""
    z, dx, dy = resample_to_grid(L.z, L.dx, L.dy, n_max)
    ny, nx = z.shape
    iy = np.round(np.linspace(0, L.z.shape[0] - 1, ny)).astype(int)
    ix = np.round(np.linspace(0, L.z.shape[1] - 1, nx)).astype(int)
    feats = {k: m[np.ix_(iy, ix)] for k, m in L.features.items()}
    lc = L.landcover[np.ix_(iy, ix)] if L.landcover is not None else None
    return Landscape(name=L.name, z=z, dx=dx, dy=dy, features=feats, landcover=lc,
                     source=L.source)


def sample_dem_text(n=80, cellsize=20.0, seed=11):
    """A synthetic ESRI ASCII DEM (two ridges + noise) for testing the upload."""
    x = np.arange(n) * cellsize
    X, Y = np.meshgrid(x, x)
    W = x[-1]
    z = (2100 + 260 * np.exp(-((X - 0.7 * W) / (0.18 * W)) ** 2)
         + 140 * np.exp(-((Y - 0.25 * W) / (0.15 * W)) ** 2)
         + 25 * smooth_noise((n, n), n / 12, seed))
    z = z[::-1, :]                                       # first row = north
    head = (f"ncols {n}\nnrows {n}\nxllcorner 0\nyllcorner 0\n"
            f"cellsize {cellsize}\nNODATA_value -9999\n")
    return head + "\n".join(" ".join(f"{v:.1f}" for v in row) for row in z) + "\n"


# --------------------------------------------------------------------------
# Synthetic landscapes
# --------------------------------------------------------------------------
PRESETS = [
    "Flat plain",
    "Steep mountain ridge",
    "Canyon",
    "Rolling hills",
    "Isolated peak",
]


def make_preset(name, width_m=1500.0, n=128, base_elev=1600.0):
    """Build a synthetic Landscape on an n x n grid spanning width_m x width_m."""
    nx = ny = int(n)
    dx = dy = width_m / (nx - 1)
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    X, Y = np.meshgrid(x, y)
    W = H = width_m
    features = {}

    if name == "Flat plain":
        z = np.full((ny, nx), base_elev)
        desc = "Flat terrain (no slope effect) - isolates wind and fuel effects."
    elif name == "Steep mountain ridge":
        # North-south ridge east of centre; crest 380 m above the western valley
        xc = 0.62 * W + 0.04 * W * np.sin(2 * np.pi * Y / H)
        sig = 0.2 * W
        z = base_elev + 250.0 * np.exp(-((X - xc) / sig) ** 2) + 0.02 * X
        desc = "N-S ridge (slopes up to ~35 deg). Ignite on the western slope to see an uphill run."
    elif name == "Canyon":
        # East-west canyon; walls rise ~260 m; floor drains gently to the west
        yc = 0.5 * H + 0.06 * H * np.sin(2 * np.pi * X / W)
        sig = 0.2 * H
        z = base_elev + 260.0 * (1 - np.exp(-((Y - yc) / sig) ** 2)) + 0.04 * X
        features["creek"] = np.abs(Y - yc) < 1.2 * dy
        desc = "E-W canyon with a non-burnable creek on the floor; fire climbs both walls."
    elif name == "Rolling hills":
        z = base_elev + 45.0 * smooth_noise((ny, nx), corr_cells=nx / 10, seed=7)
        desc = "Random rolling hills (+/- ~100 m relief)."
    elif name == "Isolated peak":
        z = base_elev + 300.0 * np.exp(-(((X - 0.55 * W) ** 2 + (Y - 0.55 * H) ** 2)
                                         / (0.22 * W) ** 2))
        desc = "Single conical peak - fire wraps around and races up its flanks."
    else:
        raise ValueError(f"Unknown landscape preset: {name}")

    return Landscape(name=name, z=z, dx=dx, dy=dy, features=features,
                     source=f"Synthetic: {desc}")


# --------------------------------------------------------------------------
# DEM upload (ESRI ASCII grid or plain text matrix)
# --------------------------------------------------------------------------
_ESRI_KEYS = {"ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
              "cellsize", "nodata_value", "dx", "dy"}


def parse_dem_text(text, default_cellsize=10.0, n_max=128, name="Uploaded DEM"):
    '''Parse an elevation grid and resample it to the simulation grid.

    Accepted formats:
      * ESRI ASCII grid (.asc): header lines ncols, nrows, xllcorner, yllcorner,
        cellsize, NODATA_value, followed by rows of elevations [m].
      * Plain matrix (.txt/.csv): whitespace-, comma- or semicolon-separated
        elevations [m]; cell size taken from `default_cellsize` [m].
    In both cases the FIRST data row is the NORTHERN edge (like an image/map).
    Cell sizes given in degrees (geographic ESRI grids) are converted to metres.
    '''
    header = {}
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").replace(";", " ").replace("\t", " ").split()
        key = parts[0].lower()
        if key in _ESRI_KEYS and len(parts) >= 2 and not rows:
            header[key] = float(parts[1])
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            if not rows:          # tolerate a single text header line
                continue
            raise ValueError(f"Could not parse DEM line: {line[:60]!r}")
    if not rows:
        raise ValueError("No numeric elevation data found in file.")
    ncol = min(len(r) for r in rows)
    if ncol != max(len(r) for r in rows):
        # ESRI files may wrap rows; flatten and reshape if header provides shape
        flat = np.array([v for r in rows for v in r], dtype=float)
        if "ncols" in header and "nrows" in header:
            z = flat[: int(header["nrows"]) * int(header["ncols"])].reshape(
                int(header["nrows"]), int(header["ncols"]))
        else:
            raise ValueError("Rows have different numbers of values.")
    else:
        z = np.array(rows, dtype=float)
    if z.shape[0] < 3 or z.shape[1] < 3:
        raise ValueError("DEM must be at least 3 x 3 cells.")

    nodata = header.get("nodata_value")
    bad = ~np.isfinite(z)
    if nodata is not None:
        bad |= np.isclose(z, nodata)
    if bad.all():
        raise ValueError("DEM contains only NODATA values.")
    if bad.any():
        z[bad] = np.nanmean(np.where(bad, np.nan, z))

    note = ""
    dx = header.get("dx", header.get("cellsize", default_cellsize))
    dy = header.get("dy", header.get("cellsize", default_cellsize))
    yll = header.get("yllcorner", header.get("yllcenter"))
    if dx < 0.05 and yll is not None and abs(yll) <= 90:
        # geographic grid: cell size in degrees
        lat = yll + 0.5 * z.shape[0] * dy
        dx = dx * 111_320.0 * np.cos(np.radians(lat))
        dy = dy * 110_540.0
        note = f" (cell size converted from degrees at lat {lat:.2f})"

    z = z[::-1, :]                       # first row = north -> row 0 = south
    zs, gdx, gdy = resample_to_grid(z, dx, dy, n_max)
    src = (f"{name}: {z.shape[1]} x {z.shape[0]} cells at {dx:.1f} x {dy:.1f} m{note}, "
           f"resampled to {zs.shape[1]} x {zs.shape[0]} cells at {gdx:.1f} x {gdy:.1f} m")
    return Landscape(name=name, z=zs, dx=gdx, dy=gdy, source=src)
