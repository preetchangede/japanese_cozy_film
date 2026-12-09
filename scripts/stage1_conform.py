"""Stage 1: temporal stabilisation + hybrid 4K upscale -> mezzanine.

For each source clip:
  * decode (BT.601 matrix as tagged) to float RGB
  * motion-adaptive temporal texture stabilisation (removes the generator's
    32/4-frame texture 'ticks')
  * save 720p stabilised proxy (FFV1 16-bit lossless) for grading work
  * 4K: Lanczos upscale of the stabilised frame + 0.8 x the out-of-band
    (>720p Nyquist) detail from Real-ESRGAN animevideov3.  Tonality, brush
    texture and steam come only from the source; ESRGAN contributes only
    edge definition the source cannot carry at 720p.
  * write 3840x2160 mezzanine (x264 yuv444p10 full-range BT.709, crf 4)
"""
import sys, os, subprocess, time, glob
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(__file__))
from io_util import decode_frames
import stabilize, esrgan

STAB = {"01": (0.08, 6), "02": (0.065, 5), "03": (0.05, 4), "04": (0.05, 4),
        "05": (0.065, 5), "06": (0.05, 4), "07": (0.05, 4), "08": (0.065, 5)}
K = 0.8
OW, OH = 3840, 2160
W = "/home/user/work"


def encoder(path, w, h, args):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
           "-s", f"{w}x{h}", "-r", "24", "-i", "-"] + args + [path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10**8)


def to16(x):
    return (np.clip(x, 0, 1) * 65535.0 + 0.5).astype("<u2").tobytes()


def main(keys):
    model = esrgan.load("animevideov3").to(memory_format=torch.channels_last)
    os.makedirs(f"{W}/stab", exist_ok=True); os.makedirs(f"{W}/mezz", exist_ok=True)
    for src in sorted(glob.glob(f"{W}/src/*.mp4")):
        k = os.path.basename(src)[:2]
        if keys and k not in keys:
            continue
        t0 = time.time()
        frames = list(decode_frames(src))
        sm, r = STAB[k]
        frames = stabilize.stabilize_clip(frames, sm, r)
        p = encoder(f"{W}/stab/{k}.mkv", 1280, 720, ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp16le"])
        for f in frames:
            p.stdin.write(to16(f))
        p.stdin.close(); p.wait()
        q = encoder(f"{W}/mezz/{k}.mkv", OW, OH,
                    ["-vf", "zscale=m=709:r=full,format=yuv444p10le", "-c:v", "libx264", "-preset", "fast",
                     "-crf", "4", "-x264-params", "aq-mode=0", "-color_range", "pc", "-colorspace", "bt709",
                     "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"])
        for i, f in enumerate(frames):
            with torch.inference_mode():
                x = torch.from_numpy(np.ascontiguousarray(f.transpose(2, 0, 1)))[None].to(memory_format=torch.channels_last)
                e = model(x)[0].clamp(0, 1).numpy().transpose(1, 2, 0)
            e = cv2.resize(e, (OW, OH), interpolation=cv2.INTER_AREA)
            e_low = cv2.resize(cv2.resize(e, (1280, 720), interpolation=cv2.INTER_AREA), (OW, OH), interpolation=cv2.INTER_LANCZOS4)
            base = cv2.resize(f, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
            hyb = base + K * (e - e_low)
            q.stdin.write(to16(hyb))
            if i % 24 == 0:
                print(f"{k} frame {i}/{len(frames)} {time.time()-t0:.0f}s", flush=True)
        q.stdin.close(); q.wait()
        print(f"{k} done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
