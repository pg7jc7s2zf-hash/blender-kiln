"""Fetch the Everest terrain: 10 x 10 km, 5 km each way from the summit.

    pip install numpy scipy pillow rasterio pyproj
    python examples/terrain/everest_data.py OUT_DIR

Writes heights.npy (501 x 501 metres, 20 m apart, north first), surface.jpg and viewer_data.js.
Elevation: Copernicus DEM GLO-30. Colour: Sentinel-2 L2A, 10 m. Both public on AWS.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter

X, Y, HALF = 492650.0, 3095880.0, 5000       # UTM 45N, the summit's published position
STEP, N = 20, 501
DEM = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
S2 = "/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/45/R/VL/"
CLEAR = "2020/10/S2A_45RVL_20201029_1_L2A"   # cloudless, hard shadows
SOFT = "2024/4/S2A_45RVL_20240401_0_L2A"     # high sun, cloud east of the summit ridge
EAST = "2025/6/S2B_45RVL_20250610_0_L2A"     # high sun, clear over the basin east of Lhotse

# name, published height, metres east and north of the centre (the grid's own local maximum)
PEAKS = [("Everest", 8849, 40, 120), ("Lhotse", 8516, 720, -2900),
         ("Lhotse Shar", 8383, 1820, -3220), ("Nuptse", 7861, -3760, -2260),
         ("Changtse", 7543, -980, 4040)]
PASSES = [("South Col", 7906, 436, -1600), ("North Col", 7020, -122, 2499)]


def heights():
    tiles = [rasterio.open(DEM.format(f"Copernicus_DSM_COG_10_{n}_00_E086_00_DEM"))
             for n in ("N27", "N28")]
    src, transform = merge(tiles, bounds=(86.8, 27.9, 87.05, 28.08))
    out = np.zeros((N, N), "f4")
    reproject(src[0], out, src_transform=transform, src_crs="EPSG:4326",
              dst_transform=from_origin(X - HALF - STEP / 2, Y + HALF + STEP / 2, STEP, STEP),
              dst_crs="EPSG:32645", resampling=Resampling.cubic)
    # A 30 m grid averages sharp summits away. Lift each named one to its published height,
    # fading out over a few hundred metres; everything else stays as measured.
    axis = np.arange(N) * STEP - HALF
    east, north = np.meshgrid(axis, -axis)
    lift = np.zeros_like(out)
    for name, height, e, n in PEAKS:
        gap = height - out[(HALF - n) // STEP, (e + HALF) // STEP]
        print(f"{name}: raised {gap:.0f} m")
        lift = np.maximum(lift, gap * np.exp(-(np.hypot(east - e, north - n) / 300) ** 1.5))
    return out + lift


def bands(scene):
    out = []
    for band in ("B04", "B03", "B02"):
        with rasterio.open(f"{S2}{scene}/{band}.tif") as src:
            window = from_bounds(X - HALF, Y - HALF, X + HALF, Y + HALF, src.transform)
            out.append(src.read(1, window=window, out_shape=(1000, 1000)).astype("f4"))
    return np.stack(out, -1)


def surface():
    clear, soft, east = bands(CLEAR), bands(SOFT), bands(EAST)
    # Shadow is lit by the sky alone: darker and bluer than sunlit snow or rock.
    shadow = (clear[..., 2] / np.maximum(clear[..., 0], 1) > 1.06) & (clear[..., 0] < 6500)
    mask = np.clip(gaussian_filter(shadow.astype("f4"), 2.5) * 1.6, 0, 1)[..., None]
    # The April scene is clouded on the Tibetan side south-east of the summit.
    yy, xx = np.mgrid[0:1000, 0:1000]
    cloudy = gaussian_filter(((xx > 510) & (yy > 280)).astype("f4"), 12)[..., None]
    fill = soft * 0.9 * (1 - cloudy) + np.minimum(east * 0.85, 10800) * cloudy
    mixed = clear * (1 - mask) + fill * mask
    return Image.fromarray((np.clip(mixed / 12500, 0, 1) ** 0.62 * 255).astype("u1"))


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    z, image = heights(), surface()
    np.save(out / "heights.npy", z)
    image = image.resize((2048, 2048), Image.LANCZOS)
    image.save(out / "surface.jpg", quality=88)
    # The page reads heights from a PNG: decimetres, high byte in red, low byte in green.
    dm = np.round(z * 10 - 50000).astype("u2")
    png = io.BytesIO()
    Image.fromarray(np.dstack([dm >> 8, dm & 255, dm * 0]).astype("u1")).save(png, "PNG",
                                                                              optimize=True)
    uri = lambda kind, raw: f"data:image/{kind};base64,{base64.b64encode(raw).decode()}"
    data = {"n": N, "step": STEP, "peaks": PEAKS, "passes": PASSES,
            "heights": uri("png", png.getvalue()),
            "surface": uri("jpeg", (out / "surface.jpg").read_bytes())}
    (out / "viewer_data.js").write_text("const TERRAIN = " + json.dumps(data) + ";\n")
    print(f"{z.min():.0f} to {z.max():.0f} m")


if __name__ == "__main__":
    main()
