import sys, os, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
import esrgan
src = {"04": ("/home/user/work/src/04_A Second Cup.mp4", 72), "08": ("/home/user/work/src/08_At the Threshold.mp4", 96), "05": ("/home/user/work/src/05_Someone Is Coming.mp4", 84)}
for name in ["animevideov3", "generalv3"]:
    m = esrgan.load(name)
    for k, (p, n) in src.items():
        fr = read_frame(p, n)
        t = time.time(); up = esrgan.upscale(m, fr); dt = time.time() - t
        up4k = cv2.resize(up, (3840, 2160), interpolation=cv2.INTER_AREA)
        np.save(f"/home/user/work/frames/up/{k}_{name}.npy", up4k.astype(np.float16))
        print(name, k, f"{dt:.1f}s", up.shape)
for k, (p, n) in src.items():
    fr = read_frame(p, n)
    lz = cv2.resize(fr, (3840, 2160), interpolation=cv2.INTER_LANCZOS4)
    np.save(f"/home/user/work/frames/up/{k}_lanczos.npy", lz.astype(np.float16))
