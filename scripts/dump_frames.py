import sys, os, glob
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
picks = {"01": [0, 96, 191], "02": [0, 84, 167], "03": [0, 84, 167], "04": [0, 72, 191], "05": [0, 84, 167], "06": [0, 96, 167], "07": [0, 72, 191], "08": [0, 96, 191]}
for f in sorted(glob.glob("/home/user/work/src/*.mp4")):
    k = os.path.basename(f)[:2]
    want = set(picks[k])
    for i, fr in enumerate(decode_frames(f)):
        if i in want:
            save_png(fr, f"/home/user/work/frames/full/{k}_{i:03d}.png")
