"""GPU (PyTorch) implementation of the finishing pipeline.

Mirrors the reference NumPy code (stabilize.py, grade.py) so results can be
verified against it, but runs at 4K on CUDA.  Tensors are (C, H, W) float32,
sRGB-encoded display values unless a name says `lin`.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False   # exact resampling / colour maths
torch.backends.cudnn.allow_tf32 = True          # fine for the SR networks

# ----------------------------------------------------------------- colour
def srgb_to_lin(x):
    x = x.clamp(min=0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = x.clamp(min=0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.pow(1 / 2.4) - 0.055)


_M1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]], dtype=torch.float64)
_M2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660]], dtype=torch.float64)
M1, M2 = _M1.float().to(DEV), _M2.float().to(DEV)
M1i, M2i = torch.linalg.inv(_M1).float().to(DEV), torch.linalg.inv(_M2).float().to(DEV)


def _mat(m, x):
    return torch.einsum("ij,jhw->ihw", m, x)


def lin_to_oklab(lin):
    return _mat(M2, _mat(M1, lin).clamp(min=0).pow(1 / 3))


def oklab_to_lin(lab):
    return _mat(M1i, _mat(M2i, lab) ** 3)


def luma(x):
    return x[0] * 0.2126 + x[1] * 0.7152 + x[2] * 0.0722


def smoothstep(a, b, x):
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------- resampling
_RCACHE = {}


def _lanczos(x, a):
    x = np.abs(x)
    out = np.where(x < 1e-8, 1.0, a * np.sin(np.pi * x) * np.sin(np.pi * x / a) / (np.pi ** 2 * x ** 2 + 1e-20))
    return np.where(x < a, out, 0.0)


def resample_matrix(n_in, n_out, kind="lanczos3"):
    key = (n_in, n_out, kind)
    if key in _RCACHE:
        return _RCACHE[key]
    s = n_out / n_in
    Wm = np.zeros((n_out, n_in), np.float64)
    if kind == "area":
        for i in range(n_out):
            a0, a1 = i / s, (i + 1) / s
            j0, j1 = int(np.floor(a0)), int(np.ceil(a1))
            for j in range(j0, j1):
                ov = min(a1, j + 1) - max(a0, j)
                if ov > 0:
                    Wm[i, min(max(j, 0), n_in - 1)] += ov
    else:
        a = 3
        stretch = max(1.0, 1.0 / s)           # antialias when downscaling
        for i in range(n_out):
            c = (i + 0.5) / s - 0.5
            j0 = int(np.floor(c - a * stretch)) + 1
            js = np.arange(j0, j0 + int(np.ceil(2 * a * stretch)) + 1)
            w = _lanczos((js - c) / stretch, a)
            for j, wj in zip(js, w):
                Wm[i, min(max(j, 0), n_in - 1)] += wj
    Wm /= Wm.sum(1, keepdims=True)
    t = torch.from_numpy(Wm).float().to(DEV)
    _RCACHE[key] = t
    return t


def resize(x, h, w, kind="lanczos3"):
    """x: (C,H,W) -> (C,h,w) with separable matrix resampling."""
    C, H, W = x.shape
    if (H, W) == (h, w):
        return x
    Wy = resample_matrix(H, h, kind); Wx = resample_matrix(W, w, kind)
    return torch.matmul(torch.matmul(Wy, x), Wx.t())


def gauss_blur(x, sigma):
    """x: (C,H,W) separable gaussian, reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t * t / (2 * sigma * sigma)); k = k / k.sum()
    C = x.shape[0]
    y = x[None]
    y = F.pad(y, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
    return y[0]


# ----------------------------------------------------------------- stabiliser
def stabilize_clip(frames, sigma_motion=0.05, r=4, motion_blur=1.5):
    """frames: (N,3,H,W) on DEV. Motion-adaptive temporal averaging (see stabilize.py)."""
    n = frames.shape[0]
    taps = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * (0.65 * r) ** 2)).tolist()
    Y = frames[:, 0] * 0.2126 + frames[:, 1] * 0.7152 + frames[:, 2] * 0.0722
    out = torch.empty_like(frames)
    for t in range(n):
        acc = frames[t] * taps[r]
        wsum = torch.full_like(Y[t], taps[r])
        for k in range(-r, r + 1):
            s = t + k
            if k == 0 or s < 0 or s >= n:
                continue
            m = gauss_blur((Y[s] - Y[t]).abs()[None], motion_blur)[0]
            w = taps[k + r] * torch.exp(-(m / sigma_motion) ** 2)
            acc = acc + frames[s] * w[None]
            wsum = wsum + w
        out[t] = (acc / wsum[None]).clamp(0, 1)
    return out


# ----------------------------------------------------------------- SR networks
class SRVGGNetCompact(nn.Module):
    def __init__(self, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1); self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1); self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x)); x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1))); x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = RDB(nf, gc); self.rdb2 = RDB(nf, gc); self.rdb3 = RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, nb=6, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1); self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1); self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1); self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_sr(name, models_dir):
    if name == "animevideov3":
        m = SRVGGNetCompact(num_conv=16); p = f"{models_dir}/realesr-animevideov3.pth"
    elif name == "generalv3":
        m = SRVGGNetCompact(num_conv=32); p = f"{models_dir}/realesr-general-x4v3.pth"
    elif name == "anime6b":
        m = RRDBNet(nb=6); p = f"{models_dir}/RealESRGAN_x4plus_anime_6B.pth"
    else:
        raise ValueError(name)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    m.load_state_dict(sd, strict=True)
    return m.eval().to(DEV).to(memory_format=torch.channels_last)


@torch.inference_mode()
def sr_x4(model, x, tile=None, pad=16):
    """x: (3,H,W) [0,1] -> (3,4H,4W). Optional tiling with overlap."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
        if tile is None:
            y = model(x[None].contiguous(memory_format=torch.channels_last))[0]
            return y.float().clamp(0, 1)
        C, H, W = x.shape
        out = torch.zeros((3, H * 4, W * 4), device=x.device)
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                ya, xa = max(0, y0 - pad), max(0, x0 - pad)
                yb, xb = min(H, y0 + tile + pad), min(W, x0 + tile + pad)
                o = model(x[None, :, ya:yb, xa:xb].contiguous(memory_format=torch.channels_last))[0].float()
                oy, ox = (y0 - ya) * 4, (x0 - xa) * 4
                th, tw = min(tile, H - y0) * 4, min(tile, W - x0) * 4
                out[:, y0 * 4:y0 * 4 + th, x0 * 4:x0 * 4 + tw] = o[:, oy:oy + th, ox:ox + tw]
        return out.clamp(0, 1)


def hybrid_upscale(x720, model, k=0.8, out_hw=(2160, 3840), tile=None):
    """Lanczos upscale of the source + k * out-of-band detail from the SR model."""
    H, W = out_hw
    base = resize(x720, H, W, "lanczos3")
    e = sr_x4(model, x720, tile=tile)                      # (3, 2880, 5120)
    e = resize(e, H, W, "area")
    e_low = resize(resize(e, x720.shape[1], x720.shape[2], "area"), H, W, "lanczos3")
    return base + k * (e - e_low)


# ----------------------------------------------------------------- grade
_CURVE_LUT = {}
LUT_N = 4096; LUT_MAX = 1.2


def _curve_lut(shot, grade_mod):
    if shot not in _CURVE_LUT:
        f = grade_mod.curve_for(shot)
        xs = np.linspace(0, LUT_MAX, LUT_N)
        _CURVE_LUT[shot] = torch.from_numpy(f(xs).astype(np.float32)).to(DEV)
    return _CURVE_LUT[shot]


def _apply_lut(lut, x):
    pos = (x.clamp(0, LUT_MAX) / LUT_MAX) * (LUT_N - 1)
    i0 = pos.floor().long().clamp(0, LUT_N - 2)
    fr = pos - i0.float()
    return lut[i0] * (1 - fr) + lut[i0 + 1] * fr


def _hue_weight(h, center, width):
    d = ((h - center + 180) % 360 - 180).abs()
    t = (1 - d / width).clamp(0, 1)
    return t ** 2 * (3 - 2 * t)


def grade(img, shot, G, bloom=True, vignette=True):
    """img (3,H,W) sRGB -> graded sRGB. G = grade module (SHOTS, LOOK, curve_for)."""
    p = G.SHOTS[shot]; L_ = G.LOOK
    _, h, w = img.shape
    lin = srgb_to_lin(img) * (2.0 ** p["exp"]) * torch.tensor(p["wb"], device=DEV).view(3, 1, 1)
    lab = lin_to_oklab(lin)
    L, a, b = lab[0], lab[1], lab[2]
    C = torch.hypot(a, b)
    H = torch.rad2deg(torch.atan2(b, a)) % 360

    gw = _hue_weight(H, 125.0, 40.0) * smoothstep(0.015, 0.045, C)
    H = H + p["g_hue"] * gw
    ww = _hue_weight(H, 65.0, 30.0) * smoothstep(0.015, 0.04, C)
    C = C * p["sat"] * (1 + (p["g_sat"] - 1) * gw) * (1 + (p["w_sat"] - 1) * ww)

    Lc = _apply_lut(_curve_lut(shot, G), L.clamp(0, 1.2))
    ratio = torch.where(L > 1e-4, (Lc / L.clamp(min=1e-4)).clamp(0.6, 1.25), torch.ones_like(L))
    C = C * ratio ** 0.35

    kk, mm = L_["chroma_knee"], L_["chroma_max"]
    over = (C - kk).clamp(min=0)
    C = torch.where(C > kk, kk + (mm - kk) * (1 - torch.exp(-over / (mm - kk))), C)
    C = C * (1 - 0.35 * smoothstep(0.88, 0.99, Lc))

    hr = torch.deg2rad(H)
    a = C * torch.cos(hr); b = C * torch.sin(hr)
    sh_w = 1 - smoothstep(0.25, 0.60, Lc)
    hi_w = smoothstep(0.62, 0.92, Lc)
    for (hue, amt), wgt in ((L_["shadow_tint"], sh_w), (L_["high_tint"], hi_w)):
        a = a + amt * wgt * math.cos(math.radians(hue))
        b = b + amt * wgt * math.sin(math.radians(hue))

    lin = oklab_to_lin(torch.stack([Lc, a, b], 0)).clamp(min=0)

    if bloom and L_["bloom_strength"] > 0:
        Y = luma(lin)
        thr = float(G.srgb_to_lin(np.float32(L_["bloom_thresh"])))
        src = lin * smoothstep(thr, thr * 3.0, Y)[None]
        sh_ = 360; sw_ = max(1, int(w * sh_ / h))
        small = resize(src, sh_, sw_, "area")
        glow = sum(gauss_blur(small, s * sh_) for s in L_["bloom_sigmas"]) / len(L_["bloom_sigmas"])
        glow = F.interpolate(glow[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        lin = lin + L_["bloom_strength"] * glow * torch.tensor(L_["bloom_tint"], device=DEV).view(3, 1, 1)

    if vignette and L_["vignette"] > 0:
        yy = torch.arange(h, device=DEV, dtype=torch.float32)[:, None]
        xx = torch.arange(w, device=DEV, dtype=torch.float32)[None, :]
        nx = (xx - w / 2) / (h / 2); ny = (yy - h / 2) / (h / 2)
        r2 = nx * nx * 0.55 + ny * ny
        lin = lin * (1 - L_["vignette"] * smoothstep(0.35, 1.9, r2))[None]

    return lin_to_srgb(lin).clamp(0, 1)


# ----------------------------------------------------------------- grain
def grain(img, seed, strength=0.0105, size_px=0.75, chroma=0.18):
    """Fine, soft, luminance-weighted film grain (applied in display space).
    strength is the mid-grey RMS amplitude; quieter in deep shade and highlights."""
    _, h, w = img.shape
    g = torch.Generator(device=DEV); g.manual_seed(int(seed))
    n = torch.randn((3, h, w), generator=g, device=DEV)
    mono = n[0:1]
    n = mono + chroma * (n - n.mean(0, keepdim=True))
    n = gauss_blur(n, size_px)
    n = n / n[0].std().clamp(min=1e-6)
    Y = luma(img)
    amp = strength * (0.35 + 2.6 * Y * (1 - Y))      # peaks in midtones
    return (img + n * amp[None]).clamp(0, 1)
