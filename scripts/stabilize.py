"""Motion-adaptive temporal texture stabiliser.

The generated clips 're-render' their fine texture at every 4th frame and,
much more strongly, every 32nd frame (latent chunk seams).  In static
regions this reads as a periodic shimmer.  We split each frame into a
low band (shading, light, shadows, mist: untouched) and a high band
(texture), and average the high band over a short temporal window with
per-pixel weights that collapse to zero wherever real motion occurs.
"""
import numpy as np
import cv2

R = 4
TAPS = np.exp(-np.arange(-R, R + 1) ** 2 / (2 * 2.6 ** 2)).astype(np.float32)
SIGMA_BAND = 0.0     # 0 = full band (seams disturb mid frequencies too)
SIGMA_MOTION = 0.05  # luma difference at which weights fall to 1/e
MOTION_BLUR = 1.5


def _luma(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def split(fr):
    if SIGMA_BAND <= 0:
        return 0.0, fr
    low = cv2.GaussianBlur(fr, (0, 0), SIGMA_BAND)
    return low, fr - low


def stabilize_clip(frames, sigma_motion=None, r=None):
    """frames: list of HxWx3 float32. Returns list of stabilised frames."""
    sm = SIGMA_MOTION if sigma_motion is None else sigma_motion
    rr = R if r is None else r
    taps = np.exp(-np.arange(-rr, rr + 1) ** 2 / (2 * (0.65 * rr) ** 2)).astype(np.float32)
    n = len(frames)
    lows, highs, Ys = [], [], []
    for f in frames:
        lo, hi = split(f)
        lows.append(lo); highs.append(hi); Ys.append(_luma(f))
    out = []
    for t in range(n):
        acc = np.zeros_like(highs[t]); wsum = np.zeros(Ys[t].shape, np.float32)
        for k in range(-rr, rr + 1):
            s = t + k
            if s < 0 or s >= n:
                continue
            if k == 0:
                w = np.full(Ys[t].shape, taps[rr], np.float32)
            else:
                m = cv2.GaussianBlur(np.abs(Ys[s] - Ys[t]), (0, 0), MOTION_BLUR)
                w = taps[k + rr] * np.exp(-(m / sm) ** 2)
            acc += highs[s] * w[..., None]
            wsum += w
        out.append(np.clip(lows[t] + acc / wsum[..., None], 0, 1).astype(np.float32))
    return out
