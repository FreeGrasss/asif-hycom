"""The ice of the European model, neXtSIM (Freegrass, 29 December 2026: "put in the model so people have options to choose"): a map of the thickness a day, two days back and as far ahead as the model goes.
Copernicus Marine, ARCTIC_ANALYSISFORECAST_PHY_ICE_002_011, dataset cmems_mod_arc_phy_anfc_nextsim_hm (3 km, every hour, new once a day). Credit: "Generated using E.U. Copernicus Marine Service Information".
The login stands in the secrets COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD. The picture has the frame and the bytes of HYCOM's "thick", so the globe reads both in the same way.
In winter the model is fed with the thickness of the satellites (CS2SMOS): close to the measurements is then no proof that it is good. Run after hycom.py, inside site/."""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import hycom as hy

OUT = Path("hycom/euro"); SET = "cmems_mod_arc_phy_anfc_nextsim_hm"


def main():
    import copernicusmarine as cm
    d = cm.open_dataset(dataset_id=SET); now = pd.Timestamp.utcnow().tz_localize(None).normalize(); end = pd.Timestamp(d.time.values[-1]); pole = hy.Pole("")
    la, lo = d.latitude.values, d.longitude.values; i = np.round((pole.lat - la[0]) / (la[1] - la[0])).astype(int); j = np.round((pole.lon - lo[0]) / (lo[1] - lo[0])).astype(int) % len(lo); gone = (i < 0) | (i >= len(la)); i = i.clip(0, len(la) - 1)
    OUT.mkdir(parents=True, exist_ok=True); days = [q for q in (now + pd.Timedelta(days=k) for k in range(-2, 11)) if q + pd.Timedelta(hours=12) <= end]; near = None; made = []
    for q in days:
        z = d.sithick.sel(time=q + pd.Timedelta(hours=12)).load().values[i, j].astype("f4"); z[gone] = np.nan
        if near is None: far, near = ndimage.distance_transform_edt(~np.isfinite(z), return_indices=True); far = far > 5        # the coast of the model is rougher than ours: up to five pixels (18 km) the nearest sea counts, the page lays its own land over it
        z = z[tuple(near)]; z[far] = np.nan; top = float(np.nanmax(z))
        if not 1.5 < top < 25 or np.nanmean(z > .05) < .05: raise ValueError(f"strange map {q.date()} {top}")
        a = np.where(np.nan_to_num(z) > .01, np.clip(np.round(np.nan_to_num(z) / 6 * 253) + 2, 2, 255), 1).astype("u1"); f = OUT / f"{q:%Y-%m-%d}.webp"; tmp = f.with_suffix(".tmp"); Image.fromarray(np.dstack([a] * 3)).save(tmp, "WEBP", lossless=True, method=4); tmp.replace(f); made.append(f"{q:%Y-%m-%d}"); print("[nextsim]", made[-1], f"highest {top:.1f} m, {f.stat().st_size / 1e6:.1f} MB", flush=True)
    for f in OUT.glob("20*.webp"):
        if f.stem not in made: f.unlink()
    g = hy.FRAMES[""]; (OUT / "euro.json").write_text(json.dumps({"updated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "run": pd.Timestamp.utcnow().strftime("%Y%m%d%H"), "now": f"{now:%Y-%m-%d}", "list": made, "frames": {"": {"n": g[0], "lim": g[1], "lon0": g[2], "cy": g[3]}}}))


try: main()
except Exception as e: print("::warning::neXtSIM:", type(e).__name__, str(e)[:300]); sys.exit(0)          # the maps of before stay
