"""The ice of the European model, neXtSIM (Freegrass, 29 December 2026: "put in the model so people have options to choose"): a map of the thickness a day, two days back and as far ahead as the model goes.
Copernicus Marine, ARCTIC_ANALYSISFORECAST_PHY_ICE_002_011, dataset cmems_mod_arc_phy_anfc_nextsim_hm (3 km, every hour, new once a day). Credit: "Generated using E.U. Copernicus Marine Service Information".
The login stands in the secrets COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD. The picture has the frame and the bytes of HYCOM's "thick", so the globe reads both in the same way.
Around Antarctica: the world model of Mercator Ocean (GLOBAL_ANALYSISFORECAST_PHY_001_024, 1/12 degree, daily means), files S_<day>.webp. Its thickness is that of the ice alone, so it is multiplied by the concentration, as the others are.
bergs(): the icebergs that radar saw in the last week.
In winter the model is fed with the thickness of the satellites (CS2SMOS): close to the measurements is then no proof that it is good. Run after hycom.py, inside site/."""
import datetime as dt, json, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import hycom as hy

OUT = Path("hycom/euro"); SET, WORLD = "cmems_mod_arc_phy_anfc_nextsim_hm", "cmems_mod_glo_phy_anfc_0.083deg_P1D-m"


def when(k): return pd.Timestamp.utcnow().tz_localize(None).normalize() + pd.Timedelta(days=k)


def save(z, f, near):
    z = z.astype("f4"); near = near or ndimage.distance_transform_edt(~np.isfinite(z), return_indices=True); far = near[0] > 5; z = z[tuple(near[1])]; z[far] = np.nan; top = float(np.nanmax(z))       # the coast of the model is rougher than ours: up to five pixels the nearest sea counts, the page lays its own land over it
    if not 1 < top < 30 or np.nanmean(z > .05) < .02: raise ValueError(f"strange map {f.name} {top}")
    a = np.where(np.nan_to_num(z) > .01, np.clip(np.round(np.nan_to_num(z) / 6 * 253) + 2, 2, 255), 1).astype("u1"); tmp = f.with_suffix(".tmp"); Image.fromarray(np.dstack([a] * 3)).save(tmp, "WEBP", lossless=True, method=4); tmp.replace(f); print("[nextsim]", f.name, f"highest {top:.1f} m, {f.stat().st_size / 1e6:.1f} MB", flush=True); return near


def cells(d, pole):
    la, lo = d.latitude.values, d.longitude.values; i = np.round((pole.lat - la[0]) / (la[1] - la[0])).astype(int); j = np.round((pole.lon - lo[0]) / (lo[1] - lo[0])).astype(int) % len(lo); gone = (i < 0) | (i >= len(la)); return i.clip(0, len(la) - 1), j, gone


def north(cm):
    d = cm.open_dataset(dataset_id=SET); end = pd.Timestamp(d.time.values[-1]); i, j, gone = cells(d, hy.Pole("")); near = None; made = []
    for q in (when(k) for k in range(-2, 11)):
        if q + pd.Timedelta(hours=12) > end: break
        z = d.sithick.sel(time=q + pd.Timedelta(hours=12)).load().values[i, j]; z[gone] = np.nan; near = save(z, OUT / f"{q:%Y-%m-%d}.webp", near); made.append(f"{q:%Y-%m-%d}")
    return made


def south(cm):
    d = cm.open_dataset(dataset_id=WORLD)[["sithick", "siconc"]].sel(latitude=slice(-80, -40)); end = pd.Timestamp(d.time.values[-1]); i, j, gone = cells(d, hy.Pole("S_")); land = None; near = None; made = []
    if land is None: land = ~np.isfinite(cm.open_dataset(dataset_id=WORLD).zos.sel(latitude=slice(-80, -40)).sel(time=when(-1), method="nearest").load().values)          # the ice is empty over open water too, the height of the sea only on land
    for q in (when(k) for k in range(-2, 11)):
        if q > end: break
        g = d.sel(time=q).load(); z = np.nan_to_num(g.sithick.values) * np.nan_to_num(g.siconc.values); z[land] = np.nan; z = z[i, j]; z[gone] = np.nan; near = save(z, OUT / f"S_{q:%Y-%m-%d}.webp", near); made.append(f"{q:%Y-%m-%d}")
    return made


def never(lo, la):
    """Seas where icebergs practically never come: Hudson Bay, the Gulf of St. Lawrence, and the water off Norway the southern Barents and the southern Kara Sea. On 29 December 2026 the largest "iceberg" there, 630 metres, lay exactly at the oil platform Goliat."""
    return (lo < -78) & (la < 66) | (lo < -69) & (la < 61.5) | (lo < -56) & (la < 51.8) | (lo > -10) & (la < 74)


BERGS = ("cmems_sat-si_arc_berg-point_nrt_ew_d", "cmems_sat-si_arc_berg-point_nrt_iw_d", "cmems_obs-si_arc_phy_berg-point-mos-rcmln_nrt_l3_P1D_irr")


def bergs(cm):
    """Every iceberg that the Danish Meteorological Institute found on radar pictures of the last week (Sentinel-1 and the Canadian RCM; SEAICE_ARC_SEAICE_L4_NRT_OBSERVATIONS_011_007). Only in open water: between the sea ice a berg can't be told apart. A computer finds them, so a ship or a rock can slip through: what it is less than half sure of is left out, and so is the Pacific side, where there are none.
    The same berg is seen by several satellites. So of every small piece of sea only the newest picture counts."""
    import shapefile
    P = []
    for i in BERGS:
        t = tempfile.mkdtemp(); names = []
        for m in (when(0), when(-20)):
            try: names = sorted(q.filename for q in cm.get(dataset_id=i, filter=f"*{m:%Y/%m}/*", dry_run=True, disable_progress_bar=True).files)
            except Exception as e: print("[bergs]", i, m.date(), repr(e)[:120])
            if names: break
        z = zipfile.ZipFile(cm.get(dataset_id=i, filter="*" + names[-1], output_directory=t, disable_progress_bar=True).files[0].file_path); z.extractall(t, [n for n in z.namelist() if n.startswith("iceberg")]); R = shapefile.Reader(next(str(f) for f in Path(t).glob("iceberg*.shp"))); n = len(P)
        for r in R.iterRecords(): r = r.as_dict(); P.append((float(r["t_seconds"]), float(r["lon"]), float(r["lat"]), float(r["IA_BLN"]), float(r["IA_BCN"] or 0)))
        print("[bergs]", names[-1], len(P) - n, flush=True)
    a = np.array(P); a = a[(a[:, 4] >= 50) & (a[:, 1] > -100) & (a[:, 1] < 105) & (a[:, 2] > 40) & (a[:, 0] > time.time() - 8 * 864e2)]; a = a[~never(a[:, 1], a[:, 2])]; new = {}; cell = [(int(q[2] * 3), int(q[1] * 3 * np.cos(np.radians(int(q[2] * 3) / 3)))) for q in a]
    for c, q in zip(cell, a): new[c] = max(new.get(c, 0), q[0])
    a = a[[q[0] > new[c] - 900 for c, q in zip(cell, a)]]; a = a[np.argsort(-a[:, 3])]
    if len(a) < 30: raise ValueError(f"only {len(a)} icebergs")
    (OUT / "bergs.json").write_text(json.dumps({"updated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "from": int(a[:, 0].min()), "to": int(a[:, 0].max()), "list": [[round(q[1], 3), round(q[2], 3), int(round(q[3] / 10) * 10), int(q[0])] for q in a]}, separators=(",", ":"))); print("[bergs]", len(a), "largest", a[0][3], "south", a[:, 2].min(), flush=True)


def main():
    import copernicusmarine as cm
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / "euro.json"; old = json.loads(f.read_text()) if f.exists() else {}; out = {"n": old.get("list", []), "s": old.get("south", [])}
    for k, do in (("n", north), ("s", south), ("bergs", bergs)):
        try: out[k] = do(cm)
        except Exception as e: print("::warning::Copernicus", k, type(e).__name__, str(e)[:300], flush=True)          # what fails keeps its maps of before
    keep = {*out["n"], *("S_" + d for d in out["s"])}
    for q in OUT.glob("*20??-??-??.webp"):
        if q.stem not in keep: q.unlink()
    g, h = hy.FRAMES[""], hy.FRAMES["S_"]; fr = lambda g: {"n": g[0], "lim": g[1], "lon0": g[2], "cy": g[3]}
    f.write_text(json.dumps({"updated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "run": pd.Timestamp.utcnow().strftime("%Y%m%d%H"), "now": f"{when(0):%Y-%m-%d}", "list": out["n"], "south": out["s"], "frames": {"": fr(g), **({"S_": fr(h)} if out["s"] else {})}}))


if __name__ == "__main__":
    try: main()
    except Exception as e: print("::warning::Copernicus:", type(e).__name__, str(e)[:300]); sys.exit(0)
