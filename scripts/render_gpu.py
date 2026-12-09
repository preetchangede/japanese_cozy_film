#!/usr/bin/env python3
"""GPU finishing render (L4) for the edit described in edl.json.

Per shot:  decode (BT.601 as tagged) -> motion-adaptive temporal stabiliser at
source res -> hybrid 4K upscale (Lanczos base + k * out-of-band ESRGAN detail,
the detail layer itself temporally stabilised so invented texture cannot
crawl) -> grade (grade.py look, OKLab) -> timeline fades / end title ->
fine film grain -> 16-bit RGB pipe -> ProRes 422 HQ master.

  python render_gpu.py test   [--keys 04,07]       model / detail-filter study
  python render_gpu.py render [--frames a:b]       master render
"""
import argparse, json, os, queue, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import torch.nn.functional as F
import io_util
import grade as G
import gpu_ops as go

ROOT = os.environ.get("APFY_ROOT", "/content/apfy")
OH, OW = 2160, 3840
# (sigma_motion, radius) of the source-texture stabiliser, per shot
STAB = {"01": (0.08, 6), "02": (0.065, 5), "03": (0.05, 4), "04": (0.05, 4),
        "05": (0.065, 5), "06": (0.05, 4), "07": (0.05, 4), "08": (0.065, 5)}
K_DETAIL = 0.8
DETAIL_R = 3              # temporal radius for the ESRGAN detail layer
DETAIL_SIGMA_SCALE = 0.6  # detail filter is stricter about motion than the base
GRAIN = dict(strength=0.0105, size_px=0.75, chroma=0.18)
TITLE_RGB = (0.925, 0.900, 0.835)   # warm shoji cream, display-referred


def clip_path(shot):
    return f"{ROOT}/src/{shot['key']}_{shot['name']}.mp4"


def load_clip(shot, start=None, count=None):
    s = shot["src_in"] if start is None else start
    n = shot["frames"] if count is None else count
    fr = np.stack(list(io_util.decode_frames(clip_path(shot), start=s, count=n)))
    return torch.from_numpy(fr).permute(0, 3, 1, 2).contiguous().to(go.DEV)


def taps(r):
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    return torch.exp(-t * t / (2 * (0.65 * r) ** 2)).tolist()


class DetailStream:
    """Temporally stabilised out-of-band ESRGAN detail for one clip.

    D_t = k * (E_t - lanczos(area720(E_t))) where E_t is the SR output brought
    to 4K by area averaging.  Output detail at t is a motion-weighted temporal
    average of D over +-r frames, with weights from blurred source-res luma
    differences (same scheme as the base stabiliser), so static texture is
    locked while moving edges keep their own per-frame detail."""

    def __init__(self, frames, model, k=K_DETAIL, r=DETAIL_R, sigma=0.03,
                 motion_blur=1.5, filt=True):
        self.f, self.model, self.k, self.r, self.sigma = frames, model, k, r, sigma
        self.mb, self.filt = motion_blur, filt
        self.Y = go.luma(frames.transpose(0, 1))            # (N,h,w)
        self.taps = taps(r)
        self.cache = {}
        self.n = frames.shape[0]

    def raw(self, i):
        if i not in self.cache:
            x = self.f[i]
            e = go.resize(go.sr_x4(self.model, x), OH, OW, "area")
            e_low = go.resize(go.resize(e, x.shape[1], x.shape[2], "area"), OH, OW, "lanczos3")
            self.cache[i] = (self.k * (e - e_low)).half()
        return self.cache[i]

    def get(self, t):
        if not self.filt:
            d = self.raw(t).float()
            self.cache.pop(t, None)
            return d
        r = self.r
        acc = self.raw(t).float() * self.taps[r]
        wsum = torch.full((1, 1, OH, OW), self.taps[r], device=go.DEV)
        for s in range(t - r, t + r + 1):
            if s == t or s < 0 or s >= self.n:
                continue
            m = go.gauss_blur((self.Y[s] - self.Y[t]).abs()[None], self.mb)[0]
            w = self.taps[s - t + r] * torch.exp(-(m / self.sigma) ** 2)
            w = F.interpolate(w[None, None], size=(OH, OW), mode="bilinear", align_corners=False)
            acc = acc + self.raw(s).float() * w[0]
            wsum = wsum + w
        for key in [k for k in self.cache if k < t - r + 1]:
            del self.cache[key]
        return acc / wsum[0]


def base_up(x):
    return go.resize(x, OH, OW, "lanczos3")


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def picture_gain(f, E):
    g = 1.0
    fi, fo = E["video_fade_in"], E["video_fade_out"]
    if f < fi["start"] + fi["frames"]:
        g *= ease((f - fi["start"] + 1) / fi["frames"])
    if f >= fo["end"] - fo["frames"]:
        g *= ease((fo["end"] - f) / fo["frames"])
    return g


def title_gain(f, T):
    a = f - T["tl_in"]
    if a < 0 or a >= T["fade_in"] + T["hold"] + T["fade_out"]:
        return 0.0
    if a < T["fade_in"]:
        return ease((a + 1) / T["fade_in"])
    if a < T["fade_in"] + T["hold"]:
        return 1.0
    return ease((T["fade_in"] + T["hold"] + T["fade_out"] - a) / T["fade_out"])


# ----------------------------------------------------------------- writer
class Writer:
    def __init__(self, path, extra=None):
        vf = "zscale=m=709:r=limited:f=spline36:d=error_diffusion,format=yuv422p10le"
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{OW}x{OH}", "-framerate", "24",
               "-i", "-", "-vf", vf,
               "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-threads", "12",
               "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
               "-colorspace", "bt709", "-color_range", "tv",
               "-movflags", "+write_colr", "-timecode", "01:00:00:00"] + (extra or []) + [path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0)
        self.q = queue.Queue(maxsize=6)
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()

    def _run(self):
        while True:
            b = self.q.get()
            if b is None:
                break
            self.p.stdin.write(b)
        self.p.stdin.close()

    def put(self, img):   # img: (3,H,W) cuda float [0,1]
        u = (img.clamp(0, 1) * 65535.0 + 0.5).to(torch.int32).permute(1, 2, 0)
        self.q.put(u.to(torch.uint16).cpu().numpy().astype("<u2").tobytes())

    def close(self):
        self.q.put(None); self.t.join()
        return self.p.wait()


# ----------------------------------------------------------------- render
def load_title(path):
    a = io_util.load_image(path)            # white-on-black antialiased mask
    a = torch.from_numpy(a[..., 0].copy()).to(go.DEV)
    return torch.tensor(TITLE_RGB, device=go.DEV).view(3, 1, 1) * a[None]


def render(args):
    E = json.load(open(f"{ROOT}/edl.json"))
    model = go.load_sr(args.model, f"{ROOT}/models")
    title = load_title(f"{ROOT}/title_3840.png") if os.path.exists(f"{ROOT}/title_3840.png") else None
    f0, f1 = (int(v) for v in args.frames.split(":")) if args.frames else (0, E["total_frames"])
    out = args.out or f"{ROOT}/out/master_prores_hq.mov"
    W = Writer(out)
    black = torch.zeros((3, OH, OW), device=go.DEV)
    by_frame = {}
    for s in E["shots"]:
        for i in range(s["frames"]):
            by_frame[s["tl_in"] + i] = (s, i)
    cur_key, frames, ds = None, None, None
    t0 = time.time(); stats = []
    for f in range(f0, f1):
        if f in by_frame:
            s, i = by_frame[f]
            if s["key"] != cur_key:
                cur_key = s["key"]
                del frames, ds; torch.cuda.empty_cache()
                sig, r = STAB[cur_key]
                frames = go.stabilize_clip(load_clip(s), sig, r)
                ds = DetailStream(frames, model, sigma=sig * DETAIL_SIGMA_SCALE, filt=not args.no_detail_filter)
                print(f"[{time.time()-t0:7.1f}s] shot {cur_key} {s['name']} loaded+stabilised", flush=True)
            img = base_up(frames[i]) + ds.get(i)
            img = go.grade(img.clamp(0, 1.0), cur_key, G)
            g = picture_gain(f, E)
            img = img * g
            if args.grain:
                img = go.grain(img, seed=1000 + f, strength=GRAIN["strength"] * g,
                               size_px=GRAIN["size_px"], chroma=GRAIN["chroma"])
        else:
            g = title_gain(f, E["title"]) if title is not None else 0.0
            if g > 0:
                img = title * g
                if args.grain:
                    img = go.grain(img, seed=1000 + f, strength=GRAIN["strength"] * g,
                                   size_px=GRAIN["size_px"], chroma=GRAIN["chroma"])
            else:
                img = black
        W.put(img)
        if f % 24 == 0:
            el = time.time() - t0
            print(f"[{el:7.1f}s] frame {f}/{f1}  {(f - f0 + 1) / max(el, 1e-6):.2f} fps", flush=True)
    rc = W.close()
    print(f"done rc={rc} in {time.time()-t0:.1f}s -> {out}", flush=True)


# ----------------------------------------------------------------- study
def study(args):
    """Compare SR models for the detail layer, measure detail flicker with and
    without the temporal detail filter, and dump graded 4K stills."""
    E = json.load(open(f"{ROOT}/edl.json"))
    shots = {s["key"]: s for s in E["shots"]}
    os.makedirs(f"{ROOT}/study", exist_ok=True)
    centres = {"01": 96, "02": 84, "03": 84, "04": 72, "05": 84, "06": 84, "07": 150, "08": 96}
    for key in args.keys.split(","):
        s = shots[key]; c = centres[key]
        sig, r = STAB[key]
        a = max(0, c - 12)
        frames = go.stabilize_clip(load_clip(s, start=a, count=25), sig, r)
        ci = c - a
        Y = go.luma(frames.transpose(0, 1))
        # static mask at 4K from source-res luma change over the window
        dyn = (Y[ci + 1:ci + 5] - Y[ci:ci + 4]).abs().amax(0)
        static = F.interpolate((go.gauss_blur(dyn[None], 2.0)[0] < 0.004).float()[None, None],
                               size=(OH, OW), mode="nearest")[0, 0] > 0.5
        for name in args.models.split(","):
            model = go.load_sr(name, f"{ROOT}/models")
            torch.cuda.synchronize(); t = time.time()
            _ = go.sr_x4(model, frames[ci]); torch.cuda.synchronize()
            t_sr = time.time() - t
            res = {}
            for filt in (False, True):
                d = DetailStream(frames, model, sigma=sig * DETAIL_SIGMA_SCALE, filt=filt)
                outs = []
                for t_ in range(ci, ci + 5):
                    outs.append(d.get(t_))
                diffs = [((outs[j + 1] - outs[j]).abs().mean(0)[static]).mean().item() for j in range(4)]
                mag = outs[0].abs().mean(0)[static].mean().item()
                res[filt] = (np.mean(diffs), mag)
                img = go.grade((base_up(frames[ci]) + outs[0]).clamp(0, 1), key, G)
                tag = f"{key}_{name}_{'filt' if filt else 'raw'}"
                arr = (img.clamp(0, 1) * 65535 + 0.5).to(torch.int32).permute(1, 2, 0).cpu().numpy().astype(np.uint16)
                import cv2
                cv2.imwrite(f"{ROOT}/study/{tag}.png", arr[..., ::-1])
            print(f"{key} {name:13s} sr {t_sr*1000:6.0f} ms | detail mag {res[False][1]:.5f} "
                  f"| frame-to-frame detail change on static px: raw {res[False][0]:.5f} filt {res[True][0]:.5f} "
                  f"| static px {static.float().mean().item():.2f}", flush=True)
            del model; torch.cuda.empty_cache()
        base = go.grade(base_up(frames[ci]).clamp(0, 1), key, G)
        arr = (base * 65535 + 0.5).to(torch.int32).permute(1, 2, 0).cpu().numpy().astype(np.uint16)
        import cv2
        cv2.imwrite(f"{ROOT}/study/{key}_lanczos.png", arr[..., ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "render"])
    ap.add_argument("--keys", default="04,07")
    ap.add_argument("--models", default="animevideov3,anime6b")
    ap.add_argument("--model", default="animevideov3")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-grain", dest="grain", action="store_false")
    ap.add_argument("--no-detail-filter", action="store_true")
    a = ap.parse_args()
    (study if a.mode == "test" else render)(a)
