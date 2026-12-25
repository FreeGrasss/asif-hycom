"""The water of the Arctic Ocean from the surface to the bottom, for the page "Under the sea" of ASIF Charts (under.html): temperature and salinity
at the 40 depths of the US Navy's model ESPC-D V02, read from HYCOM.org. The page cuts through it wherever the visitor draws a line.

  hycom/under/<day>/t.webp    temperature: 40 maps of N by N (8 a row, 5 rows, the surface first), and in the sixth row the thickness of the ice
  hycom/under/<day>/s.webp    salinity, the same 40 maps
  hycom/under/under.json      the days, the depths and what a byte means
0 is land, or not so deep. The map is the polar one of the site (45 W down), KM kilometres a cell, to 60 N.
The newest day, made new once a day, and the 15th of every month since September 2024. The older months come in little by little, a few in every run.
"""
import json, os, shutil, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import hycom as H

OUT, N, KM, STEP, EDGE = Path("hycom/under"), 342, 20.0, 4, 59.5
BUDGET = float(os.environ.get("UNDER", 18)) * 60; H.START = time.time(); H.BUDGET = BUDGET
T = {"lo": -2.2, "span": 17.0}; S = {"hi": 35.6, "span": 18.0}                    # finer steps where it matters: near freezing, and near 34.8
enc_t = lambda x: 1 + np.round(254 * np.sqrt(np.clip((x - T["lo"]) / T["span"], 0, 1)))
enc_s = lambda x: 1 + np.round(254 * (1 - np.sqrt(np.clip((S["hi"] - x) / S["span"], 0, 1))))
enc_i = lambda x: 1 + np.round(np.clip(x, 0, 6.3) * 40)

g = (np.arange(N) + .5 - N / 2) * KM; X, Y = np.meshgrid(g, -g); r = np.hypot(X, Y)
LAT, LON = 90 - 2 * np.degrees(np.arctan(r / (2 * H.R))), (np.degrees(np.arctan2(X, -Y)) - 45) % 360


class Grid:
    """From the rows and columns of the model to our map: the mean of the four points around, without the empty ones"""
    def __init__(s, src):
        s.i0 = int(np.searchsorted(src.lat, EDGE)); la, lo = src.lat[s.i0::STEP], src.lon[::STEP]; s.n, m = len(la), len(lo)
        fy, fx = (LAT - la[0]) / (la[1] - la[0]), ((LON - lo[0]) % 360) / (lo[1] - lo[0]); j, i = np.floor(fy).astype(int), np.floor(fx).astype(int); a, b = fy - j, fx - i
        s.out = (j < 0) | (LAT < 60); s.k = [(np.clip(j + dj, 0, s.n - 1), (i + di) % m, (a if dj else 1 - a) * (b if di else 1 - b)) for dj in (0, 1) for di in (0, 1)]

    def put(s, x):
        v, w = np.zeros((N, N)), np.zeros((N, N))
        for j, i, q in s.k:
            p = x[j, i]; ok = np.isfinite(p); v += np.where(ok, p, 0) * q; w += ok * q
        return np.where((w > .5) & ~s.out, v / np.maximum(w, 1e-9), np.nan)


def field(src, var, hour, grid, depth=None):
    sel = dict(time=int(np.argmin(abs(src.t - hour))), lat=slice(0, grid.n), lon=slice(None, None, STEP))
    if depth is not None:
        sel["depth"] = depth
    return grid.put(H.whole(src.ds[var].isel(lat=slice(grid.i0, None, STEP)), sel, var))


def sheet(maps, enc, more=None):
    im = np.zeros((N * (6 if more is not None else 5), N * 8), "u1")
    for k, m in enumerate(maps):
        im[k // 8 * N:(k // 8 + 1) * N, k % 8 * N:(k % 8 + 1) * N] = np.where(np.isfinite(m), enc(np.nan_to_num(m)), 0)
    if more is not None:
        im[5 * N:6 * N, :N] = np.where(np.isfinite(more), enc_i(np.nan_to_num(more)), 0)
    return Image.fromarray(im)


def make(day, src):
    if (OUT / day / "s.webp").exists():
        return
    h, t0 = H.hour(day), time.time(); y = day[:4]; got = {}
    for q, var in (("t3z", "water_temp"), ("s3z", "salinity")):
        s = src.setdefault(q + y, H.Source(f"ESPC-D-V02/{q}/{y}"))
        for k in range(3):                                                        # the server sometimes gives a broken list of times
            if s.has(h):
                break
            if k == 2 or pd.Timestamp(day) + pd.Timedelta(hours=30) > pd.Timestamp.now("UTC").tz_localize(None):
                raise KeyError(f"{q} has no {day}")
            time.sleep(15); s.open()
        s.depth = s.ds.depth.values.astype(float); grid = src.setdefault("grid", None) or Grid(s); src["grid"] = grid
        got[q] = [field(s, var, h, grid, k) for k in range(len(s.depth))]; src["depth"] = s.depth
    ice = None
    try:
        s = src.setdefault("ice" + y, H.Source(f"ESPC-D-V02/ice/{y}")); s.has(h); ice = field(s, "sih", h, src["grid"])
    except H.Late:
        raise
    except Exception as e:
        print("[under] no ice:", str(e)[:120])
    tmp = OUT / (day + ".tmp"); tmp.mkdir(parents=True, exist_ok=True)
    sheet(got["t3z"], enc_t, ice if ice is not None else np.full((N, N), np.nan)).save(tmp / "t.webp", "WEBP", lossless=True, method=6)
    sheet(got["s3z"], enc_s).save(tmp / "s.webp", "WEBP", lossless=True, method=6)
    shutil.rmtree(OUT / day, ignore_errors=True); tmp.rename(OUT / day)
    print(f"[under] {day}: {sum(f.stat().st_size for f in (OUT / day).iterdir()) / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True); src, now = {}, pd.Timestamp.now("UTC").tz_localize(None).normalize(); new = None
    for p in OUT.glob("*.tmp"):
        shutil.rmtree(p)
    try:
        for back in range(0, 6):                                                  # the newest day that is over, or today
            d = (now - pd.Timedelta(days=back)).strftime("%Y-%m-%d")
            try:
                make(d, src); new = d; break
            except (KeyError, RuntimeError) as e:
                print("[under]", d, str(e)[:100])
        for m in pd.date_range("2024-09-15", now, freq="MS").union([pd.Timestamp("2024-09-01")])[::-1]:
            d = (m + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            if d < now.strftime("%Y-%m-%d"):
                try:
                    make(d, src)
                except (KeyError, RuntimeError, H.Broken) as e:
                    print("[under]", d, str(e)[:100])
    except H.Late:
        print("[under] time is up, the rest in the next run")
    except Exception as e:
        print(f"[under] stopped: {e!r}"[:300])
    days = sorted(p.name for p in OUT.glob("20*") if (p / "s.webp").exists()); daily = [d for d in days if d[8:] != "15"]
    for d in daily[:-1]:                                                          # of the days that are not a 15th only the newest stays
        shutil.rmtree(OUT / d); days.remove(d)
    if not days:
        return print("[under] nothing yet")
    depth = src.get("depth"); old = OUT / "under.json"; depth = [float(q) for q in depth] if depth is not None else json.loads(old.read_text())["depth"]
    old.write_text(json.dumps({"updated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"), "days": days, "n": N, "km": KM, "depth": depth, "t": T, "s": S, "ice": 40}))
    print("[under]", len(days), "days, newest", days[-1])


if __name__ == "__main__":
    main()
