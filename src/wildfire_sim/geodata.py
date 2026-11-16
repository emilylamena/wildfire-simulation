"""Real-world terrain and land cover for a chosen point on the globe.

Both sources are public, need no API key, and send CORS headers, so they can be
fetched directly from the browser (Pyodide) with no backend server:

* Elevation: AWS Terrain Tiles, "Terrarium" PNG encoding
  https://registry.opendata.aws/terrain-tiles/
  elevation [m] = R*256 + G + B/256 - 32768
  (composite of SRTM, USGS 3DEP/NED, GMTED, ETOPO1 and others).

* Land cover: Esri / Impact Observatory / Microsoft Sentinel-2 10 m Land Use/
  Land Cover time series (CC BY 4.0), via the Esri ImageServer `exportImage`
  endpoint, which returns raw class codes as an uncompressed GeoTIFF.

Everything is resampled onto the simulation grid in Web Mercator (EPSG:3857).
Ground distances are mercator distances times cos(latitude).
"""
import asyncio
import io

import numpy as np

from .terrain import Landscape, bilinear_sample
from .vegetation import esri_to_veg

R_EARTH = 6378137.0                    # WGS84 / Web Mercator sphere radius [m]
ORIGIN = np.pi * R_EARTH               # half circumference [m]
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
LANDCOVER_URL = ("https://ic.imagery1.arcgis.com/arcgis/rest/services/"
                 "Sentinel2_10m_LandCover/ImageServer/exportImage")
LANDCOVER_YEAR = 2023
ATTRIBUTION = ("Elevation: AWS Terrain Tiles (Mapzen; SRTM, USGS 3DEP, GMTED, ETOPO1). "
               f"Land cover: Esri / Impact Observatory / Microsoft Sentinel-2 10 m LULC "
               f"{LANDCOVER_YEAR} (CC BY 4.0).")


def lonlat_to_merc(lon, lat):
    x = R_EARTH * np.radians(lon)
    y = R_EARTH * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


def merc_to_lonlat(x, y):
    lon = np.degrees(x / R_EARTH)
    lat = np.degrees(2 * np.arctan(np.exp(y / R_EARTH)) - np.pi / 2)
    return lon, lat


async def fetch_bytes(url):
    """GET a URL -> bytes. Uses pyfetch in the browser, urllib otherwise."""
    try:
        from pyodide.http import pyfetch  # type: ignore
    except ImportError:
        import urllib.request

        def _get():
            req = urllib.request.Request(url, headers={"User-Agent": "wildfire-sim/0.1"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        return await asyncio.to_thread(_get)
    resp = await pyfetch(url)
    if not resp.ok:
        raise IOError(f"HTTP {resp.status} for {url}")
    return await resp.bytes()


def _decode_image(b):
    from PIL import Image          # Pillow ships with Pyodide
    return np.array(Image.open(io.BytesIO(b)))


def _choose_zoom(lat, dx_target, span_merc, max_tiles=16):
    """Coarsest zoom whose pixels are <= the grid spacing, limited by a tile budget."""
    coslat = np.cos(np.radians(lat))
    z = 14
    for zz in range(1, 15):
        if 2 * ORIGIN * coslat / (256 * 2 ** zz) <= dx_target:   # ground metres per pixel
            z = zz
            break
    while z > 1 and (int(np.ceil(span_merc / (2 * ORIGIN / 2 ** z))) + 1) ** 2 > max_tiles:
        z -= 1
    return z


def grid_mercator(lat, lon, width_m, n):
    """Mercator coordinates of an n x n grid centred on (lat, lon) spanning width_m."""
    coslat = np.cos(np.radians(lat))
    xc, yc = lonlat_to_merc(lon, lat)
    g = np.linspace(-width_m / 2, width_m / 2, n)          # ground metres
    xm = xc + g / coslat
    ym = yc + g / coslat                                   # row 0 = south
    return xm, ym, coslat


async def fetch_elevation(lat, lon, width_m, n):
    xm, ym, coslat = grid_mercator(lat, lon, width_m, n)
    span = (xm[-1] - xm[0])
    z = _choose_zoom(lat, width_m / (n - 1), span)
    scale = 256 * 2 ** z / (2 * ORIGIN)                    # pixels per mercator metre
    px = (xm + ORIGIN) * scale                             # global pixel x
    py = (ORIGIN - ym) * scale                             # global pixel y (down)
    tx0, tx1 = int(px.min() // 256), int(px.max() // 256)
    ty0, ty1 = int(py.min() // 256), int(py.max() // 256)
    urls = [(tx, ty, TERRARIUM_URL.format(z=z, x=tx % 2 ** z, y=ty))
            for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    blobs = await asyncio.gather(*(fetch_bytes(u) for _, _, u in urls))
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256))
    for (tx, ty, _), b in zip(urls, blobs):
        rgb = _decode_image(b)[..., :3].astype(float)
        elev = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
        r0, c0 = (ty - ty0) * 256, (tx - tx0) * 256
        mosaic[r0:r0 + 256, c0:c0 + 256] = elev
    FX = (px - tx0 * 256)[None, :] * np.ones((n, 1))
    FY = (py - ty0 * 256)[:, None] * np.ones((1, n))
    return bilinear_sample(mosaic, FX, FY), z


async def fetch_landcover(lat, lon, width_m, n, year=LANDCOVER_YEAR):
    xm, ym, _ = grid_mercator(lat, lon, width_m, n)
    hx = 0.5 * (xm[1] - xm[0])
    t0 = int((np.datetime64(f"{year}-01-01") - np.datetime64("1970-01-01")) / np.timedelta64(1, "ms"))
    t1 = int((np.datetime64(f"{year + 1}-01-01") - np.datetime64("1970-01-01")) / np.timedelta64(1, "ms")) - 1
    url = (f"{LANDCOVER_URL}?bbox={xm[0] - hx},{ym[0] - hx},{xm[-1] + hx},{ym[-1] + hx}"
           f"&bboxSR=3857&imageSR=3857&size={n},{n}&format=tiff&pixelType=U8"
           f"&interpolation=RSP_NearestNeighbor&time={t0},{t1}&f=image")
    lc = _decode_image(await fetch_bytes(url))
    if lc.ndim == 3:
        lc = lc[..., 0]
    if lc.shape != (n, n):
        iy = np.round(np.linspace(0, lc.shape[0] - 1, n)).astype(int)
        ix = np.round(np.linspace(0, lc.shape[1] - 1, n)).astype(int)
        lc = lc[np.ix_(iy, ix)]
    return esri_to_veg(lc[::-1, :])                       # north-up image -> row 0 = south


async def load_location(lat, lon, width_m=2000.0, n=128, with_landcover=True):
    """Fetch DEM (+ land cover) around (lat, lon) -> Landscape on an n x n grid."""
    if not (-85 < lat < 85):
        raise ValueError("Latitude must be between -85 and 85 deg (Web Mercator).")
    tasks = [fetch_elevation(lat, lon, width_m, n)]
    if with_landcover:
        tasks.append(fetch_landcover(lat, lon, width_m, n))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    if isinstance(results[0], Exception):
        raise results[0]
    z, zoom = results[0]
    lc, note = None, ""
    if with_landcover:
        if isinstance(results[1], Exception):
            note = f" Land cover unavailable ({results[1]}); vegetation will be terrain-derived."
        else:
            lc = results[1]
    d = width_m / (n - 1)
    src = (f"Location {lat:.4f} deg, {lon:.4f} deg; {width_m / 1000:.1f} km x {width_m / 1000:.1f} km, "
           f"elevation tiles at zoom {zoom}.{note} {ATTRIBUTION}")
    return Landscape(name=f"{lat:.3f}, {lon:.3f}", z=z, dx=d, dy=d, landcover=lc, source=src)
