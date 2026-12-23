"""A video (and a GIF for the forum) of a whole year of ice thickness, from the daily maps this repository keeps.
Started by hand (Actions, "Video of the year"); the result lands on the branch "video". Run from the folder that holds hycom/.
START and END (YYYY-MM-DD) choose another period; without them it is everything there is, up to the newest real day."""
import datetime as dt, json, os, shutil, subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = json.loads(Path("hycom/hycom.json").read_text()); F = D["fields"]["thick"]
days = [d for d in F["daily"] if (os.environ.get("START") or "") <= d <= (os.environ.get("END") or "9999")]
# weeks before the days without a gap would make the video jump
k = len(days) - 1
while k > 0 and (dt.date.fromisoformat(days[k]) - dt.date.fromisoformat(days[k - 1])).days <= 3:
    k -= 1
days = days[max(0, k):]
COLOURS = ["#ffffff", "#faeefe", "#f3d8fd", "#edc4fc", "#e7b0fa", "#e09cf9", "#da88f8", "#d473f7", "#ce5ff5", "#c74bf4", "#c137f3", "#bb1bf5", "#ae05f9", "#9900fb", "#8700fc", "#7900fc", "#6800fc", "#5400fc", "#4000fc", "#2c00fa", "#0e00f1", "#01069b", "#03223a", "#073a4e", "#0c5069", "#156f89", "#23989b", "#32b4b4", "#46cfcf", "#5ce9e9", "#67f8f2", "#49f0c3", "#30dc93", "#1bad74", "#0c7d47", "#14751e", "#329000", "#6bcc00", "#b4e900", "#e7dc00", "#e58e00", "#e54100", "#cf0000", "#770000", "#190000"]
SCALE = [0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5]                                  # as on the page
rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in COLOURS], float)
ramp = lambda x: np.stack([np.interp(np.clip(x, 0, 1) * (len(rgb) - 1), range(len(rgb)), rgb[:, i]) for i in range(3)], -1)
v = F["lo"] + (np.arange(256) - 2) * (F["hi"] - F["lo"]) / 253
TO = 1                                                     # the standard look of the page: the colours of the Navy's maps of 2018 to 2024 (gofs in hycom.js), and dark land
LUT = ramp(np.interp(v, SCALE, np.linspace(0, 1, len(SCALE))) / TO).astype(np.uint8); LUT[0] = (44, 47, 52); LUT[1] = (16, 36, 56)
W, TOP, LOW = 1080, 84, 86
font = lambda n, bold=True: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", n)
base = Image.new("RGB", (W, TOP + W + LOW), "white"); g = ImageDraw.Draw(base); INK = "#13293d"
g.text((24, 24), "Arctic sea ice thickness", font=font(32), fill=INK)
x0, x1, y = 24, 640, TOP + W + 16
base.paste(Image.fromarray(np.repeat(ramp(np.linspace(0, 1, x1 - x0) / TO)[None].astype(np.uint8), 24, 0)), (x0, y))
for i, s in enumerate(SCALE):
    g.text((x0 + (x1 - x0) * i / (len(SCALE) - 1), y + 30), f"{s:g}", font=font(16), fill=INK, anchor="la" if i == 0 else "ra" if i == len(SCALE) - 1 else "ma")
g.text((x1 + 12, y + 1), "m", font=font(18), fill=INK)
g.text((W - 24, y), "Model: US Navy ESPC-D V02 (HYCOM)", font=font(15, False), fill=INK, anchor="ra")
g.text((W - 24, y + 24), "Made by Freegrass, ASIF Charts", font=font(15, False), fill=INK, anchor="ra")
out = Path("video"); shutil.rmtree(out, ignore_errors=True); (out / "f").mkdir(parents=True)
for n, d in enumerate(days):
    m = Image.fromarray(LUT[np.asarray(Image.open(f"hycom/{d}/thick.webp").convert("L"))]).resize((W, W), Image.LANCZOS)
    f = base.copy(); f.paste(m, (0, TOP)); ImageDraw.Draw(f).text((W - 24, 24), f"{dt.date.fromisoformat(d):%-d %B %Y}", font=font(32), fill="#e10600", anchor="ra")
    f.save(out / "f" / f"{n:04d}.png", compress_level=1)
name = f"HYCOM ice thickness {days[0]} to {days[-1]}"
hold = "tpad=stop_mode=clone:stop_duration=2"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(out / "f" / "%04d.png"), "-vf", hold, "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(out / "f" / "%04d.png"), "-vf", "select='not(mod(n,4))',setpts=N/10/TB,fps=10,scale=640:-1:flags=lanczos,tpad=stop_mode=clone:stop_duration=1.5,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none", str(out / f"{name}.gif")], check=True)
for i in (0, len(days) // 2):
    shutil.copy(out / "f" / f"{i:04d}.png", out / f"still {i}.png")
shutil.rmtree(out / "f")
for f in out.iterdir():
    print(f"[video] {f.name}: {f.stat().st_size / 1e6:.1f} MB")
print(f"[video] {len(days)} days")
