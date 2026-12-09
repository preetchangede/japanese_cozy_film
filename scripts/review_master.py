"""Technical review of the rendered master.
  * stream / tag check
  * per-frame luma and texture-flicker series vs the sources
    (texture flicker = mean |HP(f_t) - HP(f_t-1)| on luma, HP = f - blur(f)),
    including the generator's 32-frame 'tick' ratio
  * contact sheet (first / middle / last frame of every shot + fades + title)
"""
import json, subprocess, sys, os
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import io_util
R = "/content/apfy"
M = sys.argv[1] if len(sys.argv) > 1 else f"{R}/out/master_prores_hq.mov"
E = json.load(open(f"{R}/edl.json"))
w, h = 960, 540

pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                     "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,color_range,color_space,color_transfer,color_primaries,nb_read_packets",
                     "-of", "json", M], capture_output=True, text=True).stdout
print(json.dumps(json.loads(pr)["streams"][0]))

cmd = ["ffmpeg", "-v", "error", "-i", M, "-vf",
       f"zscale=w={w}:h={h}:f=spline36:min=709:rin=limited:m=709:r=full,format=rgb24", "-f", "rawvideo", "-"]
raw = subprocess.run(cmd, capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
print("decoded frames", len(fr))
Y = (fr.astype(np.float32) / 255.0) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def hp(y):
    return y - cv2.GaussianBlur(y, (0, 0), 2.0)


def flick(seq):
    H = [hp(y) for y in seq]
    return np.array([np.nan] + [np.abs(H[i] - H[i - 1]).mean() for i in range(1, len(H))])


rows = []
for s in E["shots"]:
    a = s["tl_in"]; n = s["frames"]
    my = Y[a:a + n]
    src = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in
                    io_util.decode_frames(f"{R}/src/{s['key']}_{s['name']}.mp4", count=n)])
    sy = src @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    fm, fs = flick(my), flick(sy)
    i = np.arange(n)
    tick = (i % 32 == 0) & (i > 0)
    def ratio(f):
        return np.nanmean(f[tick]) / np.nanmedian(f[~tick])
    # skip the faded frames for the mean-luma stability stat
    core = slice(48 if s["idx"] == 0 else 0, n - 48 if s["idx"] == len(E["shots"]) - 1 else n)
    lum_jit = np.abs(np.diff(my[core].mean((1, 2)))).max() * 255
    src_jit = np.abs(np.diff(sy[core].mean((1, 2)))).max() * 255
    rows.append((s["key"], np.nanmedian(fs), np.nanmedian(fm), ratio(fs), ratio(fm), src_jit, lum_jit,
                 my.mean() * 255, sy.mean() * 255))
print("shot | texture flicker median src -> master | 32-frame tick ratio src -> master | max frame-to-frame mean-luma step (8-bit) src -> master | mean luma src -> master")
for r in rows:
    print(f"{r[0]}  | {r[1]:.5f} -> {r[2]:.5f} | {r[3]:.2f} -> {r[4]:.2f} | {r[5]:.2f} -> {r[6]:.2f} | {r[8]:.1f} -> {r[7]:.1f}")

# boundary check: black head, picture start, picture end, title
print("head black max", fr[:12].max(), "| first pic frame mean", fr[12].mean().round(2),
      "| last pic frame mean", fr[1451].mean().round(2), "| post-pic black max", fr[1452:1464].max(),
      "| title peak frame mean", fr[1464 + 40].mean().round(2), "| tail black max", fr[1572:].max())

# contact sheet
picks = []
for s in E["shots"]:
    a = s["tl_in"]; n = s["frames"]
    picks += [(a, f"{s['key']} in"), (a + n // 2, f"{s['key']} mid"), (a + n - 1, f"{s['key']} out")]
picks += [(30, "fade-in"), (1430, "fade-out"), (1500, "title")]
th = [cv2.putText(cv2.resize(fr[f], (480, 270), interpolation=cv2.INTER_AREA)[..., ::-1].copy(), f"{lab} #{f}",
                  (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1) for f, lab in picks]
while len(th) % 6:
    th.append(np.zeros_like(th[0]))
sheet = np.concatenate([np.concatenate(th[i:i + 6], 1) for i in range(0, len(th), 6)], 0)
cv2.imwrite(f"{R}/review_sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
np.save(f"{R}/review_luma_means.npy", Y.mean((1, 2)))
print("sheet written")
