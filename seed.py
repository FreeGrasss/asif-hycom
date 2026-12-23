"""When the cache of the workflow is empty: take the maps that are online already, instead of asking the Navy's server again.
Looks at this repository's own site first, then at asif-gifs, where the maps were made until 23 December 2026."""
import json, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("hycom")


def get(url):
    for k in range(3):
        try:
            return urllib.request.urlopen(url, timeout=90).read()
        except Exception as e:
            err = e
    raise err


if (OUT / "hycom.json").exists():
    raise SystemExit("[seed] the maps are in the cache")
for home in ("https://freegrasss.github.io/asif-hycom/", "https://freegrasss.github.io/asif-gifs/hycom/"):
    try:
        d = json.loads(get(home + "hycom.json"))
    except Exception as e:
        print(f"[seed] {home}: {e!r}"); continue
    names = sorted({f"{day}/{k}.webp" for k, f in d["fields"].items() for day in f["days"] + f.get("year", []) + f.get("daily", [])})

    def one(name):
        try:
            b = get(home + name); (OUT / name).parent.mkdir(parents=True, exist_ok=True); (OUT / name).write_bytes(b); return 1
        except Exception as e:
            print(f"[seed] {name}: {e!r}"); return 0
    with ThreadPoolExecutor(6) as pool:
        n = sum(pool.map(one, names))
    if n:
        (OUT / "hycom.json").write_text(json.dumps(d)); print(f"[seed] {n} of {len(names)} maps from {home}"); break
