"""The instruments that hang under the ice, for the page "Under the sea" of ASIF Charts (under.html): the Ice-Tethered Profilers (ITP) and the Tethered
Ocean Profilers (TOP) of the Woods Hole Oceanographic Institution. Each climbs up and down a wire under its floe and measures temperature and salt.

  hycom/under/profilers.json          every instrument that measured in the last year: where it is, its newest profile, a few numbers
  hycom/under/profilers/<id>.webp     what it saw on its way: a column a day, a row every 2.5 metres; red = temperature, green = salinity (bytes as in under.py)

The files come from scienceweb.whoi.edu/itp/data (level 2: means per decibar, as they come in, not calibrated afterwards), one at a time with a pause, and an
instrument only when it has something new. What cannot be true is left out (good()).
"The Ice-Tethered Profiler data were collected and made available by the Ice-Tethered Profiler Program (Toole et al., 2011; Krishfield et al., 2008) based
at the Woods Hole Oceanographic Institution": doi 10.7289/v5mw2f7x
"""
import json, re, time, urllib.request, warnings
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from PIL import Image

from under import enc_s, enc_t

BASE, OUT, DZ, ROWS, YEAR = "https://scienceweb.whoi.edu/itp/data/", Path("hycom/under/profilers"), 2.5, 304, 366
Z = np.arange(ROWS) * DZ


def get(path):
    for k in range(3):
        time.sleep(1.5 + 10 * k)
        try:
            return urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "ASIF-Charts (https://github.com/FreeGrasss/asif-charts-demo)"}), timeout=120).read()
        except Exception as e:
            err = e
    raise RuntimeError(f"{path}: {err}")


def metres(p, lat):
    """Pressure to depth (Saunders 1981)"""
    return (1 - (5.92 + 5.25 * np.sin(np.radians(lat)) ** 2) * 1e-3) * p - 2.21e-6 * p * p


def sigma(t, s):
    """Density at the surface minus 1000 (UNESCO 1980, EOS-80)"""
    w = 999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2 + 1.001685e-4 * t**3 - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
    return w - 1000 + s * (.824493 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4) + s**1.5 * (-5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2) + 4.8314e-4 * s**2


freezing = lambda s: -.0575 * s + 1.710523e-3 * np.maximum(s, 0) ** 1.5 - 2.154996e-4 * s**2


def good(z, t, s):
    """One profile without what cannot be true; None when the sensor is broken"""
    ok = np.isfinite(z) & np.isfinite(t) & np.isfinite(s) & (z > 0) & (t > -2.3) & (t < 12) & (s > 10) & (s < 36.5)
    if ok.sum() < 20:
        return None
    ok[ok] = t[ok] > freezing(s[ok]) - .15; z, t, s = z[ok], t[ok], s[ok]; i = np.argsort(z); z, t, s = z[i], t[i], s[i]
    if len(z) < 20 or z[-1] - z[0] < 40:
        return None
    for a, lim in ((t, .6), (s, .8)):                                             # a single point far from its neighbours
        m = pd.Series(a).rolling(7, center=True, min_periods=1).median().values; bad = abs(a - m) > lim
        if bad.mean() > .1:
            return None
        a[bad] = m[bad]
    deep = z > 200
    if deep.any() and np.median(s[deep]) < 33.5 or np.mean(np.diff(sigma(t, s)[::5]) < -.1) > .1:       # fresh water below salt water does not stay there: the salt sensor is wrong
        return None
    return z, t, s


def numbers(z, t, s):
    """The mixed layer (0.1 kg/m3 denser than at the top), where the warm Atlantic water begins (0 degrees, coming up from the warmest point), and that point"""
    d, out = sigma(t, s), {}
    if z[0] < 15:
        k = np.flatnonzero(d > np.median(d[:4]) + .1); out["mixed"] = round(float(z[k[0]])) if len(k) else None
    q = z > 150
    if q.any() and z[-1] > 280:
        k = int(np.flatnonzero(q)[np.argmax(t[q])]); peak = float(t[k]); inside = z[k] < z[-1] - 25
        out["max"], out["at"], out["deeper"] = round(peak, 2), round(float(z[k])), not inside
        if peak > 0:
            c = np.flatnonzero(t[:k] < 0); out["warm"] = round(float(z[c[-1] + 1])) if len(c) else None
    return out


def on_rows(z, a):
    v = np.interp(Z, z, a, left=np.nan, right=np.nan); near = np.abs(Z[:, None] - z[None]).min(1); v[near > 8] = np.nan
    return v


def read(name, path):
    d = netCDF4.Dataset(path.replace("/", "_"), memory=get(path))      # from memory: one path for every file mixed them up
    c, r = d["ctd"], next((d[g] for g in ("record_info", "profile_info") if g in d.groups), None)
    f = lambda v: np.ma.filled(np.ma.asarray(v[:]).astype("f8"), np.nan); V = r.variables; start = next((k for k in V if "start" in k and "time" not in k or k in ("time", "profile_time")), None) or next((k for k in V if "start" in k), None)
    if start is None:
        raise ValueError(f"no time in {list(V)}")
    p, t, s = f(c["pressure"]), f(c["temperature"]), f(c["salinity"]); la, lo, when = f(V["latitude"]), f(V["longitude"]), f(V[start])
    if t.shape[0] != len(when) or "profile" in c["temperature"].dimensions[1]:                             # some files lie on their side
        p, t, s = p.T, t.T, s.T
    number = next((k for k in ("record_number", "profile_number") if k in V), None); which = f(V[number]) if number else np.arange(len(when)); d.close()
    if len(la) > 60 and np.nanstd(la[-60:]) < 1e-4 and np.nanstd(lo[-60:]) < 1e-4:                         # ITP 134 gave the harbour of Cambridge Bay as its place, for months
        raise ValueError(f"does not drift ({la[-1]:.2f} N {lo[-1]:.2f} E): the place cannot be right")
    keep = [np.flatnonzero(which == n) for n in np.unique(which[np.isfinite(which)])]                      # one profile can come home in several pieces: put together
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore"); p, t, s = (np.array([a[k[0]] if len(k) == 1 else np.nanmean(a[k], 0) for k in keep]) for a in (p, t, s)); la, lo, when = (np.array([a[k[0]] if len(k) == 1 else np.nanmedian(a[k]) if a is not when else np.nanmin(a[k]) for k in keep]) for a in (la, lo, when))
    first = np.nanmin(when); days, best, out = {}, None, 0
    for i in np.argsort(when):
        if not (np.isfinite(when[i]) and np.isfinite(la[i]) and 55 < la[i] <= 90):
            continue
        q = good(metres(p[i], la[i]), t[i].copy(), s[i].copy())
        if q is None:
            out += when[i] > np.nanmax(when) - 10; continue
        day = int(when[i]); size = q[0][-1] - q[0][0]; best = (when[i], la[i], lo[i], q) if best is None or size > .5 * days.get("most", 0) else best; days["most"] = max(days.get("most", 0), size)
        if day not in days or size > 1.15 * days[day][0] or size > .87 * days[day][0] and abs(when[i] % 1 - .5) < abs(days[day][1] % 1 - .5):
            days[day] = (size, when[i], la[i], lo[i], q)
    days.pop("most", None); print("[profilers]", path, "newest in the file", pd.Timestamp(np.nanmax(when) * 86400, unit="s").strftime("%Y-%m-%d %H:%M"), "· thrown out in the last ten days:", int(out), "of", int((when > np.nanmax(when) - 10).sum()))
    return first, days, best


def main():
    OUT.mkdir(parents=True, exist_ok=True); f = OUT.parent / "profilers.json"; old = {q["id"]: q for q in json.loads(f.read_text())["list"]} if f.exists() else {}
    now = pd.Timestamp.now("UTC").tz_localize(None); today = now.timestamp() / 86400; html = get("").decode("utf8", "replace"); out = []
    for d, changed in re.findall(r'href="((?:itp|top)sys\d+)/".*?(\d{4}-\d\d-\d\d \d\d:\d\d)', html):
        name = d.replace("sys", ""); kind, num = name[:3].upper(), int(name[3:]); was = old.get(name)
        if pd.Timestamp(changed) < now - pd.Timedelta(days=YEAR):
            continue
        try:
            head = get(f"{d}/{name}last.dat").decode("utf8", "replace").splitlines()[:2]; y, dd = head[1].split()[:2]; last = (pd.Timestamp(int(y), 1, 1).timestamp() / 86400) + float(dd) - 1       # "day" 1.0 is the first of January
            if last < today - YEAR:
                if not (was and was["last"] > today - YEAR):
                    continue
            if was and was.get("head") == head[1] and (OUT / f"{name}.webp").exists():
                out.append(was); continue
            first, days, best = read(name, f"{d}/{name}_level2.nc")
            keep = sorted(k for k in days if k > today - YEAR)
            if not keep or best is None:
                print("[profilers]", name, "nothing that can be used"); continue
            a = keep[0]; im = np.zeros((ROWS, keep[-1] - a + 1, 3), "u1"); path = []
            for k in keep:
                _, w, la, lo, (z, t, s) = days[k]; tt, ss = on_rows(z, t), on_rows(z, s); ok = np.isfinite(tt); n = numbers(z, t, s)
                im[:, k - a, 0] = np.where(ok, enc_t(np.nan_to_num(tt)), 0); im[:, k - a, 1] = np.where(ok, enc_s(np.nan_to_num(ss)), 0); path.append([k - a, round(float(la), 2), round(float(lo), 2), n.get("mixed"), n.get("warm"), n.get("max")])
            Image.fromarray(im).save(OUT / f"{name}.webp", "WEBP", lossless=True, method=6)
            w, la, lo, (z, t, s) = best; tt, ss = on_rows(z, t), on_rows(z, s)
            r = lambda v, n: [None if not np.isfinite(q) else round(float(q), n) for q in v]
            out.append({"id": name, "name": f"{kind} {num}", "head": head[1], "begin": round(float(first), 3), "last": round(float(w), 3), "lat": round(float(la), 2), "lon": round(float(lo), 2), "count": len(days), "from": a, "path": path, "t": r(tt, 2), "s": r(ss, 2), "top": round(float(z[0]), 1), "bottom": round(float(z[-1])), **numbers(z, t, s)})
            print(f"[profilers] {name}: {len(keep)} days, newest {pd.Timestamp(w * 86400, unit='s'):%Y-%m-%d %H:%M}, {la:.1f} N {lo:.1f} E,", numbers(z, t, s), flush=True)
        except Exception as e:
            print("[profilers]", name, repr(e)[:160])
            if was:
                out.append(was)
    out = sorted((q for q in out if q["last"] > today - YEAR), key=lambda q: -q["last"])
    for p in OUT.glob("*.webp"):
        if p.stem not in {q["id"] for q in out}:
            p.unlink()
    f.write_text(json.dumps({"updated": now.strftime("%Y-%m-%d %H:%M UTC"), "dz": DZ, "rows": ROWS, "list": out}, separators=(",", ":")))
    print("[profilers]", len(out), "instruments,", sum(q["last"] > today - 3 for q in out), "of them in the last three days,", f.stat().st_size // 1000, "KB")


if __name__ == "__main__":
    main()
