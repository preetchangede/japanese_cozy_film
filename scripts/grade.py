"""Colour grade for 'A Place for You'.

Resolution independent: spatial parameters are fractions of frame height.
Input/output: float32 RGB, sRGB-encoded display values in [0,1].

Structure
  1. per-shot balance (linear light): exposure, white balance
  2. per-shot colour (OKLab): saturation, green hue/chroma, warm chroma
  3. global look (OKLab): luminance tone curve with lifted, blue-green
     'deep forest' shade and a soft shoulder that keeps paper and water
     foam detail; restrained split tone toward the style guide's
     morning-light swatch; gentle chroma compression of neon greens
  4. optical finish (linear light): warm highlight bloom ('morning air'),
     subtle vignette
Grain and dithering are applied at the output resolution by the renderer.
"""
import numpy as np
import cv2
from scipy.interpolate import PchipInterpolator
from io_util import srgb_to_lin, lin_to_srgb, lin_to_oklab, oklab_to_lin

# ---------------------------------------------------------------- per shot
# exp: stops (linear) | wb: linear RGB gains (normalised to G) |
# sat: global chroma scale | g_hue: degrees added to greens (neg = toward olive/yellow)
# g_sat: extra chroma scale on greens | w_sat: chroma scale on warm hues (wood/skin)
# lift: extra shadow lift (added to the global toe, in sRGB luma units)
SHOTS = {
    "01": dict(exp=-0.06, wb=(1.000, 1.0, 1.00), sat=0.97, g_hue=-1.0, g_sat=0.94, w_sat=1.00, lift=0.000),
    "02": dict(exp=+0.10, wb=(1.010, 1.0, 0.985), sat=0.98, g_hue=-2.0, g_sat=0.95, w_sat=1.00, lift=0.006),
    "03": dict(exp=+0.03, wb=(1.010, 1.0, 0.990), sat=0.97, g_hue=-1.5, g_sat=0.95, w_sat=0.97, lift=0.004),
    "04": dict(exp=+0.00, wb=(1.000, 1.0, 1.000), sat=0.98, g_hue=-1.0, g_sat=0.97, w_sat=0.98, lift=0.000),
    "05": dict(exp=+0.09, wb=(1.030, 1.0, 0.970), sat=0.94, g_hue=-5.0, g_sat=0.88, w_sat=1.00, lift=0.007),
    "06": dict(exp=+0.02, wb=(1.000, 1.0, 1.000), sat=0.98, g_hue=-1.0, g_sat=0.97, w_sat=0.98, lift=0.000),
    "07": dict(exp=+0.02, wb=(0.985, 1.0, 1.020), sat=0.98, g_hue=-1.0, g_sat=0.97, w_sat=0.90, lift=0.006),
    "08": dict(exp=-0.02, wb=(0.990, 1.0, 1.010), sat=0.99, g_hue=0.0, g_sat=1.00, w_sat=0.96, lift=0.000),
}

# ---------------------------------------------------------------- global look
LOOK = dict(
    # tone curve control points in sRGB luma (in -> out)
    curve=[(0.0, 0.030), (0.04, 0.062), (0.12, 0.128), (0.30, 0.300),
           (0.55, 0.555), (0.78, 0.770), (0.90, 0.872), (0.97, 0.928), (1.0, 0.945)],
    shadow_tint=(178.0, 0.010),   # (hue deg, chroma) added in deep shade: 'deep forest'
    high_tint=(88.0, 0.008),      # warm morning light in highlights
    chroma_knee=0.105, chroma_max=0.155,  # soft gamut compression in OKLab C
    bloom_thresh=0.55, bloom_strength=0.065, bloom_sigmas=(0.006, 0.025, 0.07),
    bloom_tint=(1.0, 0.90, 0.72),
    vignette=0.10,
)


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _build_curve(points, lift):
    xs = np.array([p[0] for p in points], np.float64)
    ys = np.array([p[1] for p in points], np.float64)
    ys = ys + lift * (1 - _smoothstep(0.0, 0.35, xs))
    # express the curve on OKLab L (cube root of linear luminance)
    Lx = np.cbrt(srgb_to_lin(xs))
    Ly = np.cbrt(srgb_to_lin(ys))
    return PchipInterpolator(Lx, Ly, extrapolate=True)


_CURVES = {}


def curve_for(shot):
    if shot not in _CURVES:
        _CURVES[shot] = _build_curve(LOOK["curve"], SHOTS[shot]["lift"])
    return _CURVES[shot]


def _hue_weight(h, center, width):
    d = np.abs((h - center + 180) % 360 - 180)
    return np.clip(1 - d / width, 0, 1) ** 2 * (3 - 2 * np.clip(1 - d / width, 0, 1))


def grade(img, shot, bloom=True, vignette=True):
    p = SHOTS[shot]
    h, w = img.shape[:2]
    lin = srgb_to_lin(img.astype(np.float32))
    lin = lin * (2.0 ** p["exp"]) * np.array(p["wb"], np.float32)

    lab = lin_to_oklab(lin.reshape(-1, 3)).reshape(h, w, 3)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    H = np.degrees(np.arctan2(b, a)) % 360

    # --- per-shot colour
    gw = _hue_weight(H, 125.0, 40.0) * _smoothstep(0.015, 0.045, C)
    H = H + p["g_hue"] * gw
    ww = _hue_weight(H, 65.0, 30.0) * _smoothstep(0.015, 0.04, C)
    C = C * p["sat"] * (1 + (p["g_sat"] - 1) * gw) * (1 + (p["w_sat"] - 1) * ww)

    # --- global tone (luminance only; hue preserved)
    Lc = curve_for(shot)(np.clip(L, 0, 1.2)).astype(np.float32)
    # keep chroma proportional where we lift deep shade, so shade stays coloured but soft
    C = C * np.where(L > 1e-4, np.clip(Lc / np.maximum(L, 1e-4), 0.6, 1.25), 1.0) ** 0.35

    # --- soft gamut compression (tames neon greens / hot oranges)
    k, m = LOOK["chroma_knee"], LOOK["chroma_max"]
    over = np.maximum(C - k, 0)
    C = np.where(C > k, k + (m - k) * (1 - np.exp(-over / (m - k))), C)
    # less chroma in the very brightest highlights (paper, foam, sun) - like film
    C = C * (1 - 0.35 * _smoothstep(0.88, 0.99, Lc))

    a = C * np.cos(np.radians(H)); b = C * np.sin(np.radians(H))
    # --- split tone
    sh_w = 1 - _smoothstep(0.25, 0.60, Lc)
    hi_w = _smoothstep(0.62, 0.92, Lc)
    for (hue, amt), wgt in ((LOOK["shadow_tint"], sh_w), (LOOK["high_tint"], hi_w)):
        a = a + amt * wgt * np.cos(np.radians(hue))
        b = b + amt * wgt * np.sin(np.radians(hue))

    lin = oklab_to_lin(np.stack([Lc, a, b], -1).reshape(-1, 3)).reshape(h, w, 3)
    lin = np.clip(lin, 0, None)

    # --- optical finish
    if bloom and LOOK["bloom_strength"] > 0:
        Y = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
        thr = srgb_to_lin(np.float32(LOOK["bloom_thresh"]))
        src = lin * (_smoothstep(thr, thr * 3.0, Y))[..., None]
        # work at reduced resolution for speed
        scale = 360.0 / h
        small = cv2.resize(src, (max(1, int(w * scale)), 360), interpolation=cv2.INTER_AREA)
        glow = np.zeros_like(small)
        for s in LOOK["bloom_sigmas"]:
            glow += cv2.GaussianBlur(small, (0, 0), s * 360)
        glow /= len(LOOK["bloom_sigmas"])
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        lin = lin + LOOK["bloom_strength"] * glow * np.array(LOOK["bloom_tint"], np.float32)

    if vignette and LOOK["vignette"] > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w / 2) / (h / 2); ny = (yy - h / 2) / (h / 2)
        r2 = (nx * nx * 0.55 + ny * ny)  # oval, wider than tall
        v = 1 - LOOK["vignette"] * _smoothstep(0.35, 1.9, r2)
        lin = lin * v[..., None]

    return np.clip(lin_to_srgb(lin), 0, 1).astype(np.float32)
