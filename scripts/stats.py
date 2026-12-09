import sys, glob, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *

def describe(name, frames):
    a = np.stack(frames).reshape(-1, 3)
    Y = luma(a)
    lab = lin_to_oklab(srgb_to_lin(a))
    C = np.hypot(lab[:, 1], lab[:, 2])
    p = np.percentile(Y, [1, 5, 25, 50, 75, 95, 99])
    # neutral-ish highlights (top 10% luma, low chroma) -> white balance cue
    hi = (Y > np.percentile(Y, 90)) & (C < 0.06)
    wb = a[hi].mean(0) if hi.sum() > 100 else np.array([np.nan] * 3)
    # shadows tint
    lo = Y < np.percentile(Y, 10)
    sh = lab[lo][:, 1:].mean(0)
    mid = (Y > np.percentile(Y, 40)) & (Y < np.percentile(Y, 60))
    md = lab[mid][:, 1:].mean(0)
    print(f"{name:28s} Y% {' '.join(f'{v:.3f}' for v in p)} | meanRGB {a.mean(0).round(3)} | "
          f"chroma mean {C.mean():.3f} p90 {np.percentile(C,90):.3f} | hiWB {np.round(wb,3)} | "
          f"shadow ab {sh.round(4)} mid ab {md.round(4)}")

if __name__ == "__main__":
    for f in sorted(glob.glob("/home/user/work/src/*.mp4")):
        frs = [fr[::2, ::2] for i, fr in enumerate(decode_frames(f)) if i % 24 == 0]
        describe(os.path.basename(f)[:-4], frs)
    for f in sorted(glob.glob("/home/user/work/refs/*.jpg")):
        describe("REF " + os.path.basename(f)[:-4], [load_image(f, (640, 360))])
