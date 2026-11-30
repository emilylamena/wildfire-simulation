"""Real elevation and land cover around a point on the globe (optional).

Both sources are free, need no key, and allow requests from any web page (CORS),
so the browser version can download them directly:

  Elevation:  AWS Terrain Tiles, "Terrarium" PNGs, https://registry.opendata.aws/terrain-tiles/
              elevation [m] = R*256 + G + B/256 - 32768
  Land cover: Esri / Impact Observatory / Microsoft Sentinel-2 10 m land cover (CC BY 4.0),
              from Esri's ImageServer exportImage, which returns the class codes as a TIFF.

Both are put on the simulation grid in Web Mercator coordinates. A ground distance
is a Mercator distance times cos(latitude).
"""
import asyncio
import io

import numpy as np

from .landscape import Landscape, bilinear_sample

# Esri land-cover codes -> our vegetation codes (see VEG_CLASSES in landscape.py)
ESRI_LC_TO_VEG = {0: 4,    # no data            -> shrub
                  1: 1,    # water              -> water
                  2: 5,    # trees              -> timber
                  4: 7,    # flooded vegetation -> wetland
                  5: 6,    # crops              -> cropland
                  7: 8,    # built area         -> built-up
                  8: 0,    # bare ground        -> rock / bare
                  9: 9,    # snow / ice         -> snow / ice
                  10: 4,   # clouds             -> shrub
                  11: 3}   # rangeland          -> grass

R_EARTH = 6378137.0                    # Web Mercator sphere radius [m]
ORIGIN = np.pi * R_EARTH               # half the circumference [m]
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
LANDCOVER_URL = ("https://ic.imagery1.arcgis.com/arcgis/rest/services/"
                 "Sentinel2_10m_LandCover/ImageServer/exportImage")
LANDCOVER_YEAR = 2023
ATTRIBUTION = ("Elevation: AWS Terrain Tiles (Mapzen; SRTM, USGS 3DEP, GMTED, ETOPO1). "
               f"Land cover: Esri / Impact Observatory / Microsoft Sentinel-2 10 m LULC "
               f"{LANDCOVER_YEAR} (CC BY 4.0).")


def esri_to_veg(lc):
    """Convert a grid of Esri land-cover codes to our vegetation codes."""
    lut = np.full(256, 4, dtype=np.int16)                            # anything unknown -> shrub
    for k, v in ESRI_LC_TO_VEG.items():
        lut[k] = v                                                   # fill the lookup table
    return lut[np.asarray(lc, dtype=np.uint8)]                       # look up every cell


def lonlat_to_merc(lon, lat):
    """Longitude/latitude [deg] -> Web Mercator x, y [m]."""
    x = R_EARTH * np.radians(lon)
    y = R_EARTH * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


def merc_to_lonlat(x, y):
    """Web Mercator x, y [m] -> longitude/latitude [deg]."""
    lon = np.degrees(x / R_EARTH)
    lat = np.degrees(2 * np.arctan(np.exp(y / R_EARTH)) - np.pi / 2)
    return lon, lat


async def fetch_bytes(url):
    """Download a URL. Uses pyfetch in the browser (Pyodide) and urllib otherwise."""
    try:
        from pyodide.http import pyfetch                             # only exists in Pyodide
    except ImportError:
        import urllib.request

        def get():
            req = urllib.request.Request(url, headers={"User-Agent": "wildfire-sim"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        return await asyncio.to_thread(get)                          # don't block the event loop
    resp = await pyfetch(url)
    if not resp.ok:
        raise IOError(f"HTTP {resp.status} for {url}")
    return await resp.bytes()


def decode_image(b):
    """PNG/TIFF bytes -> NumPy array."""
    from PIL import Image                                            # Pillow comes with Pyodide
    return np.array(Image.open(io.BytesIO(b)))


def choose_zoom(lat, dx_target, span_merc, max_tiles=16):
    """Coarsest tile zoom whose pixels are no bigger than the grid spacing (at most 16 tiles)."""
    coslat = np.cos(np.radians(lat))
    z = 14                                                           # finest zoom we use
    for zz in range(1, 15):
        if 2 * ORIGIN * coslat / (256 * 2 ** zz) <= dx_target:       # ground metres per pixel
            z = zz
            break
    while z > 1 and (int(np.ceil(span_merc / (2 * ORIGIN / 2 ** z))) + 1) ** 2 > max_tiles:
        z -= 1                                                       # too many tiles: zoom out
    return z


def grid_mercator(lat, lon, width_m, n):
    """Mercator coordinates of an n x n grid centred on (lat, lon), width_m on a side."""
    coslat = np.cos(np.radians(lat))
    xc, yc = lonlat_to_merc(lon, lat)                                # centre in Mercator
    g = np.linspace(-width_m / 2, width_m / 2, n)                    # ground offsets [m]
    return xc + g / coslat, yc + g / coslat, coslat                  # row 0 = south


async def fetch_elevation(lat, lon, width_m, n):
    """Elevation on the n x n grid [m], and the tile zoom used."""
    xm, ym, _ = grid_mercator(lat, lon, width_m, n)
    z = choose_zoom(lat, width_m / (n - 1), xm[-1] - xm[0])          # tile zoom level
    scale = 256 * 2 ** z / (2 * ORIGIN)                              # pixels per Mercator metre
    px = (xm + ORIGIN) * scale                                       # global pixel x of each column
    py = (ORIGIN - ym) * scale                                       # global pixel y (counts down)
    tx0, tx1 = int(px.min() // 256), int(px.max() // 256)            # tiles needed in x
    ty0, ty1 = int(py.min() // 256), int(py.max() // 256)            # tiles needed in y
    tiles = [(tx, ty, TERRARIUM_URL.format(z=z, x=tx % 2 ** z, y=ty))
             for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    blobs = await asyncio.gather(*(fetch_bytes(u) for _, _, u in tiles))   # download all at once
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256))  # tiles stitched together
    for (tx, ty, _), b in zip(tiles, blobs):
        rgb = decode_image(b)[..., :3].astype(float)                 # red, green, blue
        elev = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768   # Terrarium decoding
        r0, c0 = (ty - ty0) * 256, (tx - tx0) * 256                  # where this tile goes
        mosaic[r0:r0 + 256, c0:c0 + 256] = elev
    FX = (px - tx0 * 256)[None, :] * np.ones((n, 1))                 # pixel columns to sample
    FY = (py - ty0 * 256)[:, None] * np.ones((1, n))                 # pixel rows to sample
    return bilinear_sample(mosaic, FX, FY), z


async def fetch_landcover(lat, lon, width_m, n, year=LANDCOVER_YEAR):
    """Vegetation codes on the n x n grid, from the Esri land-cover service."""
    xm, ym, _ = grid_mercator(lat, lon, width_m, n)
    h = 0.5 * (xm[1] - xm[0])                                        # half a cell, so pixels are centred
    epoch = np.datetime64("1970-01-01")
    t0 = int((np.datetime64(f"{year}-01-01") - epoch) / np.timedelta64(1, "ms"))      # start of year
    t1 = int((np.datetime64(f"{year + 1}-01-01") - epoch) / np.timedelta64(1, "ms")) - 1  # end of year
    url = (f"{LANDCOVER_URL}?bbox={xm[0] - h},{ym[0] - h},{xm[-1] + h},{ym[-1] + h}"
           f"&bboxSR=3857&imageSR=3857&size={n},{n}&format=tiff&pixelType=U8"
           f"&interpolation=RSP_NearestNeighbor&time={t0},{t1}&f=image")
    lc = decode_image(await fetch_bytes(url))                        # class codes
    if lc.ndim == 3:
        lc = lc[..., 0]                                              # keep one band
    if lc.shape != (n, n):                                           # server sent another size
        iy = np.round(np.linspace(0, lc.shape[0] - 1, n)).astype(int)
        ix = np.round(np.linspace(0, lc.shape[1] - 1, n)).astype(int)
        lc = lc[np.ix_(iy, ix)]
    return esri_to_veg(lc[::-1, :])                                  # image is north-up; row 0 = south


async def load_location(lat, lon, width_m=2000.0, n=128, with_landcover=True):
    """Download elevation (and land cover) around (lat, lon) and return a Landscape."""
    if not (-85 < lat < 85):
        raise ValueError("Latitude must be between -85 and 85 deg (Web Mercator limit).")
    tasks = [fetch_elevation(lat, lon, width_m, n)]
    if with_landcover:
        tasks.append(fetch_landcover(lat, lon, width_m, n))
    results = await asyncio.gather(*tasks, return_exceptions=True)   # both downloads at once
    if isinstance(results[0], Exception):
        raise results[0]                                             # no elevation = no landscape
    z, zoom = results[0]
    lc, note = None, ""
    if with_landcover:
        if isinstance(results[1], Exception):                        # land cover is optional
            note = f" Land cover unavailable ({results[1]}), so vegetation is terrain-derived."
        else:
            lc = results[1]
    d = width_m / (n - 1)                                            # grid spacing [m]
    src = (f"Location {lat:.4f} deg, {lon:.4f} deg; {width_m / 1000:.1f} km x {width_m / 1000:.1f} km, "
           f"elevation tiles at zoom {zoom}.{note} {ATTRIBUTION}")
    return Landscape(name=f"{lat:.3f}, {lon:.3f}", z=z, dx=d, dy=d, landcover=lc, source=src)
