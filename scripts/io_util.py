"""Frame I/O helpers for the 'A Place for You' finishing pipeline.

Sources are H.264 yuv420p, limited range, tagged matrix=smpte170m (BT.601),
primaries=bt709, transfer=iec61966-2-1 (sRGB). We decode with the tagged
matrix into float32 RGB (display-referred sRGB code values, 0..1).
"""
import subprocess
import numpy as np

W, H = 1280, 720


def decode_frames(path, w=W, h=H, start=0, count=None, matrix="170m"):
    """Yield float32 HxWx3 RGB frames in [0,1]."""
    vf = (f"zscale=matrixin={matrix}:rangein=limited:range=full:filter=spline36,"
          "format=gbrpf32le")
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)
    fsize = w * h * 3 * 4
    i = 0
    try:
        while True:
            buf = p.stdout.read(fsize)
            if len(buf) < fsize:
                break
            if i >= start and (count is None or i < start + count):
                planes = np.frombuffer(buf, np.float32).reshape(3, h, w)
                # gbrp plane order: G, B, R
                rgb = np.stack([planes[2], planes[0], planes[1]], axis=-1)
                yield np.clip(rgb, 0.0, 1.0)
            i += 1
            if count is not None and i >= start + count:
                break
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def read_frame(path, n):
    for f in decode_frames(path, start=n, count=1):
        return f


def to_u8(img):
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def save_png(img, path):
    from PIL import Image
    Image.fromarray(to_u8(img)).save(path)


def load_image(path, size=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


# --- colour maths -----------------------------------------------------------

def srgb_to_lin(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


# OKLab (Björn Ottosson) – perceptual space used for hue/chroma work
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
_M1i = np.linalg.inv(_M1).astype(np.float32)
_M2i = np.linalg.inv(_M2).astype(np.float32)


def lin_to_oklab(lin):
    lms = lin @ _M1.T
    lms = np.cbrt(np.clip(lms, 0, None))
    return lms @ _M2.T


def oklab_to_lin(lab):
    lms = lab @ _M2i.T
    return (lms ** 3) @ _M1i.T
