import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
for f in sorted(glob.glob("/home/user/work/src/*.mp4")):
    fr = list(decode_frames(f, count=40))
    g = [luma(x) for x in fr]
    d = [np.abs(g[i]-g[i-1]).mean()*1000 for i in range(1, 40)]
    # high-frequency energy per frame (detail) to see sharpness swing across GOP
    hf = []
    for x in g:
        lap = np.abs(4*x[1:-1,1:-1]-x[:-2,1:-1]-x[2:,1:-1]-x[1:-1,:-2]-x[1:-1,2:]).mean()*1000
        hf.append(lap)
    print(os.path.basename(f)[:-4][:20].ljust(20), "diff 28-35:", ' '.join(f'{v:.1f}' for v in d[27:35]), "| HF f0..39 sel:", ' '.join(f'{hf[i]:.1f}' for i in [0,8,16,24,30,31,32,33,36]))
    if f.endswith("Morning Hills.mp4"):
        save_png(np.clip(np.abs(fr[32]-fr[31])*8,0,1), "/home/user/work/frames/gop_diff_01.png")
        save_png(np.clip(np.abs(fr[31]-fr[30])*8,0,1), "/home/user/work/frames/gop_diff_01_normal.png")
