"""The maps of the HYCOM page of ASIF Charts (hycom.html), from the ice and ocean model of the US Navy, ESPC-D V02
(HYCOM + CICE), read from HYCOM.org at the full resolution of the model (0.04 by 0.08 degrees).

Every map is a picture of numbers that the page colours itself: a polar map of N by N pixels, one byte a pixel:
0 = land, 1 = nothing here (no ice, or not so deep), 2 to 255 = lo to hi of the field in hycom.json.
Drift and currents have two numbers: red = to the right, green = up, blue = 0 land, 1 nothing, 255 a value.
  hycom/<day>/<map>.webp      the last DAYS days, and the forecast (days after "now" in hycom.json)
  hycom/<day>/S_<map>.webp    the same for Antarctica
  hycom/<day>/<map>_s.webp    a small one of the newest day, for the buttons
Thickness, concentration, salinity and temperature are the values at 12:00 UTC. Drift, currents and sea level are the mean of
00, 06, 12 and 18 UTC, so that the tides are out of it. Opening is worked out from that drift (its divergence).

Since 24 December 2026 the map of the Arctic reaches 1,800 km further at the top (and 900 km at the sides), so that the whole Sea of
Okhotsk and Hokkaido are on it (Freegrass): 2500 instead of 2000 pixels, still 3.6 km each; the old map is rows 500 to 2500, columns 250 to 2250.
Older days were enlarged (enlarge()), and the ice of the Sea of Okhotsk is laid into them afterwards from small reads (patch()).
"short" in hycom.json: the days that still miss that part. "made": of every map the run of the model that it was made from.

The folder is kept between runs (cache of the workflow), so a day is fetched once. The server can be very slow: the script
stops after BUDGET minutes and goes on in the next run, the newest day and the forecast first.
"""
import json, os, shutil, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image

DODS, T0 = "https://tds.hycom.org/thredds/dodsC/", pd.Timestamp("2000-01-01")
N, LIM, BIG, WIDE, UP, R, OUT = 2000, 3600.0, 2500, 4500.0, 900.0, 6371.0, Path("hycom")
DAYS, WEEKS, BUDGET = int(os.environ.get("DAYS", 61)), int(os.environ.get("WEEKS", 52)), float(os.environ.get("BUDGET", 25)) * 60
START = time.time()
#        name on the page, unit, lowest, highest, days kept (every how many), in the forecast too
FIELDS = {
    "thick": ("Ice thickness", "m", 0, 6, 1, True), "open": ("Ice opening and closing", "% a day", -20, 20, 1, True),
    "drift": ("Ice drift", "km a day", -90, 90, 1, True), "conc": ("Ice concentration", "%", 0, 100, 1, True),
    "sss": ("Salinity at the surface", "psu", 5, 36, 2, False), "sst": ("Temperature at the surface", "°C", -2, 16, 2, True),
    "current": ("Currents at the surface", "cm/s", -120, 120, 2, False), "ssh": ("Sea surface height", "m", -1.6, 1.6, 2, False),
    "t100": ("Temperature at 100 m", "°C", -2, 12, 5, False), "t300": ("Temperature at 300 m", "°C", -2, 10, 5, False),
    "t700": ("Temperature at 700 m", "°C", -1.5, 8, 5, False), "s100": ("Salinity at 100 m", "psu", 30, 36, 5, False),
    "S_thick": ("Ice thickness", "m", 0, 6, 2, True), "S_open": ("Ice opening and closing", "% a day", -20, 20, 2, True),
    "S_drift": ("Ice drift", "km a day", -90, 90, 2, True), "S_conc": ("Ice concentration", "%", 0, 100, 2, True)}
# the frames: pixels, half the width in km, the longitude that points down (up for Antarctica), the middle in km above the Pole on the picture, the edge of what is read, and the columns
FRAMES = {"": (BIG, WIDE, -45, UP, 40, None), "S_": (N, LIM, 0, 0, 46, None)}
NEAR = (BIG, WIDE, -45, UP, 40, (120, 180))                # the same picture, but only the columns of the Sea of Okhotsk are read: ten times less
zone_of = lambda k: k[:2] if k[:2] in FRAMES else ""
YEAR, DAILY = ("thick", "conc"), "thick"                     # these also week by week for a year; and this one for every day of it


class Late(Exception):
    pass


def check():
    if time.time() - START > BUDGET:
        raise Late()


class Source:
    """One dataset of the server, opened when it is needed, with the times worked out."""
    def __init__(s, path):
        s.path, s.ds = path, None

    def open(s):
        for k in range(5):
            check()
            try:
                s.ds = xr.open_dataset(DODS + s.path, decode_times=False); break
            except Exception as e:
                print(f"[hycom] {s.path}, attempt {k + 1}: {str(e)[:90]}", flush=True); time.sleep(20 * (k + 1))
        else:
            raise RuntimeError(f"{s.path} does not open")
        since = pd.Timestamp(s.ds["time"].attrs["units"].split("since")[1].replace("UTC", "").strip())
        s.t = np.round(s.ds["time"].values.astype(float) + (since - T0) / pd.Timedelta(hours=1), 2)
        s.lat, s.lon = s.ds.lat.values.astype(float), s.ds.lon.values.astype(float)
        return s

    def has(s, hour):
        if s.ds is None:
            s.open()
        return bool((abs(s.t - hour) < .1).any())

    def last(s):
        if s.ds is None:
            s.open()
        return float(s.t[-1])

    def read(s, var, hour, pole, depth=None):
        if not s.has(hour):
            raise KeyError(f"{var} has no {T0 + pd.Timedelta(hours=hour)}")
        i, rows = int(np.argmin(abs(s.t - hour))), pole.rows(s)
        sel = dict(time=i, lat=rows, lon=slice(pole.i0, pole.i1))
        if depth is not None:
            sel["depth"] = int(np.argmin(abs(s.ds.depth.values - depth)))
        for k in range(4):
            check()
            try:
                t = time.time(); x = whole(s.ds[var], sel, var)
                if time.time() - t > 60:
                    print(f"[hycom] slow: {var} {T0 + pd.Timedelta(hours=hour)} took {time.time() - t:.0f} s for {x.size / 1e6:.1f} million numbers", flush=True)
                return pole.put(x)
            except Exception as e:
                print(f"[hycom] {var}, attempt {k + 1}: {str(e)[:90]}", flush=True); time.sleep(15 * (k + 1))
        raise RuntimeError(f"{var} could not be read")


# what can be true in the sea; anything else is not a number from the model but a broken answer
REAL = {"sss": (0, 46), "sst": (-4, 42), "sic": (-.01, 1.01), "sih": (-.01, 60), "siu": (-6, 6), "siv": (-6, 6), "ssu": (-9, 9), "ssv": (-9, 9), "surf_el": (-9, 9), "water_temp": (-4, 42), "salinity": (0, 46)}


class Broken(Exception):
    pass


def whole(field, sel, var):
    """Read in blocks of rows, and check every one. On 24 December 2026 the server broke off in the middle of an answer: the library only wrote
    "DAP DATADDS packet is apparently too short" and gave back rubbish as if nothing was wrong, and that was on the site (Freegrass saw it)."""
    rows, out, n = sel["lat"], [], 260
    for a in range(rows.start, rows.stop, n):
        for k in range(4):
            check(); sys.stderr.flush(); keep = os.dup(2)
            with tempfile.TemporaryFile() as log:
                os.dup2(log.fileno(), 2)
                try:
                    x = field.isel(**{**sel, "lat": slice(a, min(a + n, rows.stop))}).values.astype("f4"); err = None
                except Exception as e:
                    err = e
                finally:
                    os.dup2(keep, 2); os.close(keep)
                log.seek(0); said = log.read().decode("utf8", "replace").strip()
            if err is None and "ERR" not in said and "short" not in said:
                q = x[np.isfinite(x)]; lo, hi = REAL[var]
                if not q.size or (q.min() >= lo and q.max() <= hi):
                    out.append(x); break
                err = Broken(f"numbers from {q.min():.3g} to {q.max():.3g}")
            print(f"[hycom] {var}, rows {a}: broken answer, attempt {k + 1}: {str(err or said)[:110]}", flush=True); time.sleep(8 * (k + 1))
        else:
            raise Broken(f"{var} did not come in whole")
    return np.concatenate(out)


def rubbish(f):
    """True when a map jumps from pixel to pixel, as no sea does: made from a broken answer"""
    im = np.asarray(Image.open(f).convert("RGB")).astype(int); n = len(im); top = 1500 if n == BIG else n // 2; q = im[top - 520:top + 520, n // 2 - 520:n // 2 + 520]
    for c in range(2 if f.stem.removeprefix("S_") in ("drift", "current") else 1):
        a = q[..., c]; ok = (a > 1) if q[..., 0].std() == q[..., 2].std() else (q[..., 2] == 255)
        for d in (np.abs(np.diff(a, axis=0))[ok[1:] & ok[:-1]], np.abs(np.diff(a, axis=1))[ok[:, 1:] & ok[:, :-1]]):
            if d.size > 5000 and d.mean() > 22:
                return True
    return False


class Pole:
    """The polar map: 45 W at the bottom for the Arctic, 0 at the top for Antarctica."""
    def __init__(s, zone, frame=None):
        s.n, s.lim, lon0, cy, s.edge, s.span = frame or FRAMES[zone]; s.north, s.land = zone != "S_", None
        g = (np.arange(s.n) + .5) / s.n * 2 * s.lim - s.lim; X, Y = np.meshgrid(g, -g + cy); r = np.hypot(X, Y)
        s.lat = 90 - 2 * np.degrees(np.arctan(r / (2 * R))); s.a = np.arctan2(X, -Y if s.north else Y)
        s.lon = (np.degrees(s.a) + lon0) % 360; s.out = s.lat < s.edge + .1
        if not s.north:
            s.lat = -s.lat
        s.i = None

    def rows(s, src):
        if s.i is None:
            if s.north:
                s.j0, s.j1 = int(np.searchsorted(src.lat, s.edge)), len(src.lat)
            else:
                s.j0, s.j1 = 0, int(np.searchsorted(src.lat, -s.edge))
            s.i0, s.i1 = 0, len(src.lon)
            if s.span:                                       # a small piece of the world: read only that
                lo = src.lon % 360; col = np.flatnonzero((lo >= s.span[0]) & (lo <= s.span[1])); s.i0, s.i1 = int(col[0]), int(col[-1]) + 1; s.j1 = int(np.searchsorted(src.lat, 68))
            la = src.lat[s.j0:s.j1]; s.i = np.round((s.lon - src.lon[0]) / (src.lon[1] - src.lon[0])).astype(int) % len(src.lon) - s.i0
            j = np.round((s.lat - la[0]) / (la[1] - la[0])).astype(int); s.gone = s.out | (j < 0) | (j >= len(la)) | (s.i < 0) | (s.i >= s.i1 - s.i0); s.j = np.clip(j, 0, len(la) - 1); s.i = np.clip(s.i, 0, s.i1 - s.i0 - 1)
        return slice(s.j0, s.j1)

    def put(s, x):
        p = x[s.j, s.i]; p[s.gone] = np.nan
        return p

    def turn(s, e, n):                                       # east and north to right and up on the map
        c, q = np.cos(s.a), np.sin(s.a)
        return (e * c - n * q, e * q + n * c) if s.north else (e * c + n * q, -e * q + n * c)


def smooth(a):
    """Mean of 3 by 3 pixels, without the empty ones: the grid of the model gives a fine pattern in the opening otherwise."""
    ok = np.isfinite(a); z = np.where(ok, a, 0).astype("f8"); w = ok.astype("f8")
    for ax in (0, 1):
        z = z + np.roll(z, 1, ax) + np.roll(z, -1, ax); w = w + np.roll(w, 1, ax) + np.roll(w, -1, ax)
    return np.where(ok, z / np.maximum(w, 1), np.nan)


def save(pole, key, day, a, b=None):
    lo, hi = FIELDS[key][2:4]
    enc = lambda x: np.where(np.isfinite(x), np.clip(np.round((np.nan_to_num(x) - lo) / (hi - lo) * 253) + 2, 2, 255), 1).astype("u1")
    if b is None:
        x = enc(a); x[pole.land] = 0; im = np.dstack([x] * 3)
    else:
        m = np.where(np.isfinite(a), 255, 1).astype("u1"); m[pole.land] = 0; im = np.dstack([enc(a), enc(b), m]); im[m < 255, :2] = 1
    (OUT / day).mkdir(parents=True, exist_ok=True); tmp = OUT / day / f"{key}.tmp"
    Image.fromarray(im).save(tmp, "WEBP", lossless=True, method=4); tmp.replace(OUT / day / f"{key}.webp")


def hour(day, h=12):
    return (pd.Timestamp(day) - T0) / pd.Timedelta(hours=1) + h


MADE, SHORT = {}, set()                                     # "day/map" -> the run it was made from ("day" when that day is over); and the maps without the Sea of Okhotsk
def done(day, key, run):
    MADE[f"{day}/{key}"] = run; SHORT.discard(f"{day}/{key}")


def make(day, keys, src, poles, run="day"):
    """The maps of one day that are not there yet, or that were made from another run. Every map that is ready counts, also when the time is up halfway (before 24 December 2026 a slow run began again at the first map every time)."""
    want = [k for k in keys if not (OUT / day / f"{k}.webp").exists() or MADE.get(f"{day}/{k}", "day") != run]
    if not want:
        return
    s = time.time(); four = [hour(day, h) for h in (0, 6, 12, 18)]; mid = hour(day)
    for pre in FRAMES:
        mine = [k for k in want if zone_of(k) == pre]
        if not mine:
            continue
        pole, ice, south = poles[pre], src["ice"], pre == "S_"
        salt = None
        if pole.land is None:
            if not south:
                pole.land = arctic_land(ice, mid, pole)
            else:
                salt = ice.read("sss", mid, pole); pole.land = np.isnan(salt) & ~pole.gone
            if south:
                pole.land |= pole.gone & ~pole.out              # the model stops at 80 S: ice shelf and land
        no = None
        if any(k[len(pre):] in ("thick", "conc", "drift", "open") for k in mine):
            conc = ice.read("sic", mid, pole); no = ~(conc > .15)
        for k in mine:
            check(); q = k[len(pre):]
            if q == "conc":
                a = conc * 100; a[no] = np.nan; save(pole, k, day, a); done(day, k, run)
            elif q == "thick":
                a = ice.read("sih", mid, pole); a[no] = np.nan; save(pole, k, day, a); done(day, k, run)
            elif q in ("sss", "sst"):
                save(pole, k, day, salt if q == "sss" and salt is not None else ice.read(q, mid, pole)); done(day, k, run)
            elif q == "ssh":
                save(pole, k, day, np.mean([src["ssh"].read("surf_el", h, pole) for h in four], axis=0)); done(day, k, run)
            elif q == "current":
                u, v = (np.mean([ice.read(n, h, pole) for h in four], axis=0) for n in ("ssu", "ssv")); u, v = pole.turn(u, v); save(pole, k, day, u * 100, v * 100); done(day, k, run)
            elif q[0] in "ts" and q[1:].isdigit():
                save(pole, k, day, src["t3z" if q[0] == "t" else "s3z"].read("water_temp" if q[0] == "t" else "salinity", mid, pole, depth=float(q[1:]))); done(day, k, run)
        both = [k for k in mine if k[len(pre):] in ("drift", "open")]
        if both:
            u, v = (np.mean([ice.read(n, h, pole) for h in four], axis=0) for n in ("siu", "siv")); u, v = pole.turn(u, v)
            u[no] = np.nan; v[no] = np.nan
            if pre + "drift" in both:
                save(pole, pre + "drift", day, u * 86.4, v * 86.4); done(day, pre + "drift", run)
            if pre + "open" in both:
                d = 2 * pole.lim * 1000 / pole.n; u, v = smooth(u), smooth(v); o = (np.gradient(u, d, axis=1) - np.gradient(v, d, axis=0)) * 86400 * 100
                if not south:
                    o[:500] = np.nan                         # not in the Sea of Okhotsk: so far south the grid of the model gives only stripes
                save(pole, pre + "open", day, o); done(day, pre + "open", run)
    print(f"[hycom] {day}: {', '.join(want)} in {time.time() - s:.0f} s", flush=True)


def arctic_land(ice, mid, pole):
    """The land of the model on the map of the Arctic: read once, then kept"""
    f = OUT / "land.png"
    if f.exists():
        return np.asarray(Image.open(f)) > 0
    land = np.isnan(ice.read("sss", mid, pole)) & ~pole.gone; Image.fromarray((land * 255).astype("u1")).save(f); return land


def bigger(job):
    f, land = job; im = np.asarray(Image.open(f).convert("RGB"))
    if im.shape[0] != N:
        return None
    out = np.ones((BIG, BIG, 3), "u1"); out[land] = 0; out[500:2500, 250:2250] = im; tmp = f.with_suffix(".tmp"); Image.fromarray(out).save(tmp, "WEBP", lossless=True, method=2); tmp.replace(f); return f"{f.parent.name}/{f.stem}"


def enlarge(ice, mid, pole):
    """Once: every map of the Arctic of before the larger frame gets the new size, with the coast, and is noted in SHORT"""
    files = [f for f in OUT.glob("20*/*.webp") if f.stem in FIELDS and not f.stem.startswith("S_")]; files = [f for f in files if Image.open(f).size[0] == N]
    if not files:
        return
    from concurrent.futures import ProcessPoolExecutor
    pole.land = arctic_land(ice, mid, pole)
    with ProcessPoolExecutor() as pool:
        got = [g for g in pool.map(bigger, [(f, pole.land) for f in files], chunksize=8) if g]
    SHORT.update(g for g in got if not g.endswith("/open")); print(f"[hycom] {len(got)} maps have the larger frame now, {(time.time() - START) / 60:.0f} minutes", flush=True)


def patch(day, keys, src, near, land):
    """The ice of the Sea of Okhotsk in a map that was made before the larger frame"""
    keys = [k for k in keys if f"{day}/{k}" in SHORT and (OUT / day / f"{k}.webp").exists()]
    if not keys:
        return
    s, ice, mid = time.time(), src["ice"], hour(day); conc = ice.read("sic", mid, near); no = ~(conc > .15); new = np.zeros((BIG, BIG), bool); new[:500] = True; new &= ~near.gone & ~land
    for k in keys:
        if k == "drift":
            u, v = (np.mean([ice.read(n, hour(day, h), near) for h in (0, 6, 12, 18)], axis=0) for n in ("siu", "siv")); u, v = near.turn(u, v); got = [u * 86.4, v * 86.4]
        else:
            got = [conc * 100 if k == "conc" else ice.read("sih", mid, near)]
        lo, hi = FIELDS[k][2:4]; ok = new & ~no & np.isfinite(got[0]); f = OUT / day / f"{k}.webp"; im = np.asarray(Image.open(f).convert("RGB")).copy()
        for c in range(3):
            x = got[min(c, len(got) - 1)]; im[..., c][ok] = 255 if k == "drift" and c == 2 else np.clip(np.round((x[ok] - lo) / (hi - lo) * 253) + 2, 2, 255).astype("u1")
        tmp = f.with_suffix(".tmp"); Image.fromarray(im).save(tmp, "WEBP", lossless=True, method=4); tmp.replace(f); SHORT.discard(f"{day}/{k}")
    print(f"[hycom] {day}: the Sea of Okhotsk in {', '.join(keys)}, {time.time() - s:.0f} s", flush=True)


def past_day(day, keys, src, poles):
    """A day of the past. The server misses a few (5 March 2026, for example): say so and go on with the next one."""
    try:
        make(day, keys, src, poles)
    except (KeyError, Broken) as e:
        print(f"[hycom] {day} is left out: {e}", flush=True)


def clean():
    """Once for every map: rubbish goes away and is made again. "looked" remembers which ones are fine"""
    f0 = OUT / "looked.json"; seen = json.loads(f0.read_text()) if f0.exists() else {}; out = {}
    for f in list(OUT.glob("20*/*.webp")):
        if not f.exists():
            continue
        k = f"{f.parent.name}/{f.stem}"; t = int(f.stat().st_mtime)
        if f.stem.endswith("_s") or f.stem.removeprefix("S_") == "open":
            continue
        if seen.get(k) != t and rubbish(f):
            print(f"[hycom] {k} is rubbish: away with it", flush=True); 
            for g in {f.stem, f.stem.replace("drift", "open")}:  # the opening comes from the same drift
                for h in (f"{g}.webp", f"{g}_s.webp"):
                    (f.parent / h).unlink(missing_ok=True)
                MADE.pop(f"{f.parent.name}/{g}", None); SHORT.discard(f"{f.parent.name}/{g}")
            continue
        out[k] = t
    f0.write_text(json.dumps(out))


def main():
    OUT.mkdir(exist_ok=True); year = pd.Timestamp.utcnow().year
    poles = {z: Pole(z) for z in FRAMES}; years = {}
    def past(day):                                           # every year has its own dataset, and they are newer than the one with all years
        y = int(day[:4])
        return years.setdefault(y, {k: Source(f"ESPC-D-V02/{k}/{y}") for k in ("ice", "ssh", "t3z", "s3z")})
    coming = {k: Source(f"FMRC_ESPC-D-V02_{k}/FMRC_ESPC-D-V02_{k}_best.ncd") for k in ("ice", "ssh", "t3z", "s3z")}
    old = json.loads((OUT / "hycom.json").read_text()) if (OUT / "hycom.json").exists() else {}
    now, ahead, run, date = old.get("now"), old.get("ahead", []), old.get("run"), lambda d: d.strftime("%Y-%m-%d")
    plan, weeks, redo = {}, [], set(old.get("redo", [])); MADE.update(old.get("made", {})); SHORT.update(old.get("short", [])); clean(); whole = old.get("whole")      # whole: the newest run of the model that was seen; redo: past days that still have maps of a forecast
    if "made" not in old:                                          # the first time: what is a forecast now was made from "whole", all the rest from the day itself
        MADE.update({f"{p.parent.name}/{p.stem}": whole or "old" for p in OUT.glob("20*/*.webp") if not p.stem.endswith("_s") and (p.parent.name in ahead or p.parent.name in redo)})
    try:
        try:
            end = past(str(year))["ice"].last()
        except (RuntimeError, IndexError):                   # the first weeks of January: the dataset of the new year is not there yet, or still empty (is the server down, then the rule below keeps us from going back in time)
            if pd.Timestamp.utcnow().dayofyear > 45:
                raise                                        # the server is down, it is not a new year
            end = past(str(year - 1))["ice"].last()
        newest = pd.Timestamp(T0 + pd.Timedelta(hours=end)).normalize()
        if end < hour(newest, 18):
            newest -= pd.Timedelta(days=1)                   # the last day is not complete yet
        if old.get("now") and date(newest) < old["now"]:       # 29 December 2026: the server was down, the script took last year for the newest, and threw a year of maps away
            raise RuntimeError(f"the server says {date(newest)}, but we already have {old['now']}")
        now = date(newest); print(f"[hycom] the newest whole day is {now}")
        plan = {date(newest - pd.Timedelta(days=n)): [k for k, f in FIELDS.items() if n == 0 or (newest - pd.Timedelta(days=n)).toordinal() % f[4] == 0] for n in range(DAYS)}
        weeks = [date(newest - pd.Timedelta(days=n)) for n in range(DAYS, WEEKS * 7) if (newest - pd.Timedelta(days=n)).toordinal() % 7 == 0]
        ice = past(now)["ice"]; ice.has(hour(now)); enlarge(ice, hour(now), poles[""])
        first_maps = lambda keys: [k for k in keys if k in ("thick", "conc")]      # these for every day first: when the server is slow, the rest comes in the next run
        make(now, first_maps(plan[now]), past(now), poles)
        try:                                                 # the forecast: made again when the model has a new run
            last = pd.Timestamp(T0 + pd.Timedelta(hours=coming["ice"].last())); got = []; run = date(last - pd.Timedelta(hours=192)); soon = [k for k, f in FIELDS.items() if f[5]]      # a run looks 192 hours ahead
            for keys in (first_maps(soon), None):
                if keys is None:
                    make(now, plan[now], past(now), poles); keys = soon
                for n in range(1, 11):
                    d = newest + pd.Timedelta(days=n)
                    if last < d + pd.Timedelta(hours=18):
                        break
                    make(date(d), keys, coming, poles, run=run)
                    if date(d) not in got:
                        got.append(date(d)); ahead = got + [x for x in ahead if x > got[-1]]
            ahead = got; whole = run
        except Late:
            raise
        except Exception as e:
            print(f"[hycom] no new forecast: {e!r}")
        make(now, plan[now], past(now), poles)               # when there was no forecast
        near, land = Pole("", NEAR), arctic_land(past(now)["ice"], hour(now), poles[""])
        for keys in (("thick", "conc"), ("drift",)):         # the Sea of Okhotsk in the older days, the newest first
            for d in list(plan)[1:]:
                try:
                    patch(d, keys, past(d), near, land)
                except (KeyError, Broken) as e:
                    print(f"[hycom] {d} stays without the Sea of Okhotsk: {e}", flush=True)
        for d in list(plan)[1:]:
            past_day(d, plan[d], past(d), poles)
        for d in weeks:
            past_day(d, YEAR, past(d), poles)
        for n in range(DAYS, WEEKS * 7):                     # last, because nothing waits for it: every day of the year
            d = date(newest - pd.Timedelta(days=n)); past_day(d, (DAILY,), past(d), poles)
    except Late:
        print("[hycom] out of time: the rest comes in the next run")
    except Exception as e:
        print(f"[hycom] stopped: {e!r}")
    if any(Image.open(f).size[0] == N for f in OUT.glob("20*/thick.webp")):
        raise SystemExit("[hycom] the maps don't have the larger frame yet: nothing is published, the site stays as it was")
    if not now or not (OUT / now).exists():
        raise SystemExit("[hycom] nothing to show yet")
    clean()
    # what is no longer needed goes away; what is a forecast of the past becomes the real day when that is made
    first = date(pd.Timestamp(now) - pd.Timedelta(days=DAYS - 1)); oldest = date(pd.Timestamp(now) - pd.Timedelta(days=WEEKS * 7))
    ahead = [d for d in ahead if d > now]
    for p in sorted(OUT.glob("20*")):
        d = p.name
        if d > now and d not in ahead or d < oldest:
            shutil.rmtree(p); continue
        for f in p.glob("*"):
            k = f.stem.removesuffix("_s"); keep = f.suffix == ".webp" and k in FIELDS and (d >= now or d >= first and pd.Timestamp(d).toordinal() % FIELDS[k][4] == 0 or k == DAILY or k in YEAR and pd.Timestamp(d).toordinal() % 7 == 0) and not (f.stem.endswith("_s") and d != now)
            if not keep:
                f.unlink()
    for f in (OUT / now).glob("*.webp"):
        if not f.stem.endswith("_s"):
            im = np.asarray(Image.open(f)); w = len(im); m = w // 8; Image.fromarray(im[750:2250:10, 500:2000:10] if w == BIG else im[m:w - m:max(1, w // 200), m:w - m:max(1, w // 200)]).save(f.with_name(f.stem + "_s.webp"), lossless=True)
    have = lambda k: sorted(p.parent.name for p in OUT.glob(f"20*/{k}.webp"))
    out = {"updated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "now": now, "run": max(run or now, now), "ahead": ahead, "redo": sorted({q[:10] for q, v in MADE.items() if v != "day" and q[:10] <= now}), "whole": whole, "n": N, "lim": LIM, "frames": {z: {"n": f[0], "lim": f[1], "lon0": f[2], "cy": f[3]} for z, f in FRAMES.items()}, "checked": True, "short": sorted(q for q in SHORT if (OUT / f"{q}.webp").exists()), "made": {q: v for q, v in MADE.items() if v != "day" and (OUT / f"{q}.webp").exists()},
           "fields": {k: {"name": f[0], "unit": f[1], "lo": f[2], "hi": f[3], "days": [d for d in have(k) if d >= first],
                          **({"year": [d for d in have(k) if d <= now and pd.Timestamp(d).toordinal() % 7 == 0]} if k in YEAR else {}), **({"daily": [d for d in have(k) if d <= now]} if k == DAILY else {})} for k, f in FIELDS.items() if have(k)}}
    (OUT / "hycom.json").write_text(json.dumps(out, indent=1))
    print(f"[hycom] {sum(f.stat().st_size for f in OUT.rglob('*.webp')) / 1e6:.0f} MB, {len(have('thick'))} days of thickness, forecast to {ahead[-1] if ahead else 'none'}, {(time.time() - START) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
