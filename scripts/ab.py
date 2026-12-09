import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
import grade
k, n = sys.argv[1], sys.argv[2]
src = load_image(f"/home/user/work/frames/full/{k}_{n}.png")
g = grade.grade(src, k)
# split-screen: left half source, right half graded, with a thin divider
out = src.copy(); out[:, 640:] = g[:, 640:]; out[:, 639:641] = 1.0
save_png(out, f"/home/user/work/frames/ab_{k}.png")
