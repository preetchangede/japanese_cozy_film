import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
roi = {"02": (300, 560, 380, 480)}  # y0,y1,x0,x1 host/screen area in Open Door
for f in sorted(glob.glob("/home/user/work/src/*.mp4")):
    k = os.path.basename(f)[:2]
    prev = None; d = []; dr = []; lum = []
    for fr in decode_frames(f):
        g = luma(fr)
        lum.append(g.mean())
        if prev is not None:
            d.append(np.abs(g - prev).mean())
            if k in roi:
                y0,y1,x0,x1 = roi[k]; dr.append(np.abs(g[y0:y1,x0:x1]-prev[y0:y1,x0:x1]).mean())
        prev = g
    d = np.array(d); lum = np.array(lum)
    # per-second summary of motion, and outlier frames
    per_s = [d[max(0,s*24-1):(s+1)*24-1].mean() for s in range(len(lum)//24)]
    z = (d - np.median(d)) / (np.median(np.abs(d - np.median(d))) + 1e-6)
    print(f"{os.path.basename(f)[:-4]:24s} motion/s {' '.join(f'{v*1000:5.1f}' for v in per_s)} | luma drift {lum[0]:.3f}->{lum[-1]:.3f} (min {lum.min():.3f} max {lum.max():.3f}) | spikes {[(int(i+1), round(float(z[i]),1)) for i in np.argsort(-z)[:3]]}")
    if dr:
        dr = np.array(dr); print("   ROI motion per 6f:", ' '.join(f'{dr[i:i+6].mean()*1000:.0f}' for i in range(0, len(dr), 6)))
